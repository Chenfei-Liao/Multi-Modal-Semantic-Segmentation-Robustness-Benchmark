"""Unified CLI runner for MMSS-Bench (EMM / RMM / NM / Clean)."""

from __future__ import annotations

import argparse
import time
import sysconfig
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from .checkpoints import PRESETS, official_checkpoint
from .evaluator import (
    EvalOptions,
    RobustnessEvaluator,
    cleanup_distributed,
    init_distributed,
    set_reproducible_seed,
)
from .reporting import render_markdown_report, save_report


def _load_yaml_config(cfg_path: str) -> Dict[str, Any]:
    path = Path(cfg_path)
    if cfg_path == "configs/deliver_rgbdel.yaml" and not path.exists():
        path = Path(sysconfig.get_path("data")) / "share/mmss-bench" / cfg_path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_checkpoint_into_model(model, model_path: Path, is_main: bool = True) -> None:
    import torch

    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    ckpt = torch.load(str(model_path), map_location="cpu")
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        elif "model" in ckpt:
            ckpt = ckpt["model"]

    # Strip DDP 'module.' prefix if present
    cleaned = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in ckpt.items()
    }
    from semseg.models import GeminiFusion, StitchFusion

    msg = model.load_state_dict(cleaned, strict=isinstance(model, (GeminiFusion, StitchFusion)))
    if is_main:
        print(f"[MMSS-Bench] Loaded checkpoint: {model_path}")
        if msg.missing_keys or msg.unexpected_keys:
            print(f"[MMSS-Bench] load_state_dict info: {msg}")


def _build_dataset_and_model(cfg: Dict[str, Any], args: argparse.Namespace, case: Optional[str]):
    from semseg import datasets as semseg_datasets
    from semseg import models as semseg_models
    from semseg.augmentations_mm import get_val_augmentation

    eval_cfg = cfg["EVAL"]
    dataset_cfg = cfg["DATASET"]
    model_cfg = cfg["MODEL"]

    modals = list(args.modals) if args.modals else list(dataset_cfg["MODALS"])
    dataset_root = args.data_root or dataset_cfg["ROOT"]
    dataset_name = dataset_cfg["NAME"]
    model_name = args.model_name or model_cfg["NAME"]
    backbone = args.backbone or model_cfg["BACKBONE"]
    if not args.backbone and model_name in PRESETS and model_name != model_cfg["NAME"]:
        backbone = PRESETS[model_name][0]

    transform = get_val_augmentation(eval_cfg["IMAGE_SIZE"])
    if not hasattr(semseg_datasets, dataset_name):
        raise ValueError(f"Unknown dataset '{dataset_name}' in semseg.datasets")
    dataset_cls = getattr(semseg_datasets, dataset_name)
    dataset = dataset_cls(dataset_root, args.split, transform, modals, case)

    if not hasattr(semseg_models, model_name):
        raise ValueError(
            f"Unknown model '{model_name}' in semseg.models. "
            "Register your custom model in semseg/models/__init__.py or use RobustnessEvaluator directly."
        )
    model_cls = getattr(semseg_models, model_name)
    model = model_cls(backbone, dataset.n_classes, modals)
    return dataset, model, modals, model_name, backbone


def build_arg_parser(default_modes: Optional[Sequence[str]] = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mmss-bench",
        description="MMSS-Bench: Unified Multi-Modal Semantic Segmentation Robustness Benchmark (EMM / RMM / NM)",
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default="configs/deliver_rgbdel.yaml",
        help="Path to YAML config file (default: configs/deliver_rgbdel.yaml).",
    )
    parser.add_argument(
        "--mode",
        nargs="+",
        default=list(default_modes) if default_modes else ["all"],
        choices=["clean", "emm", "rmm", "nm", "all"],
        help="Evaluation scenario(s) to run (default: all -> emm + rmm + nm).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Override EVAL.MODEL_PATH from YAML.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Select CMNeXt, GeminiFusion or StitchFusion for DELIVER RGBDEL auto-download, or override MODEL.NAME.",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        help="Override MODEL.BACKBONE from YAML.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override DATASET.ROOT from YAML.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Dataset split to evaluate (default: val).",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=None,
        help="Optional DELIVER weather/corner cases (e.g., cloud fog night rain sun). Default: all.",
    )
    parser.add_argument(
        "--modals",
        nargs="+",
        default=None,
        help="Override modality list, e.g., img depth event lidar.",
    )
    parser.add_argument(
        "--rmm-ratios",
        type=float,
        nargs="+",
        default=[0.75, 0.5, 0.25],
        help="Random-missing pixel ratios for RMM (default: 0.75 0.5 0.25).",
    )
    parser.add_argument(
        "--nm-levels",
        type=str,
        nargs="+",
        default=["low", "mid", "high"],
        help="Noisy modality levels: low/mid/high or 0/1/2 (default: low mid high).",
    )
    parser.add_argument(
        "--failure-probs",
        type=float,
        nargs="+",
        default=[0.2, 0.1, 0.05],
        help="Independent Bernoulli modality failure probabilities p (default: 0.2 0.1 0.05).",
    )
    parser.add_argument(
        "--gaussian-exclude",
        type=str,
        nargs="+",
        default=["E"],
        help="Modalities excluded from Gaussian noise in NM (default: E).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override EVAL.BATCH_SIZE from YAML.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader num_workers (default: min(4, batch_size)).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override (e.g., cuda, cuda:0, cpu).",
    )
    parser.add_argument(
        "--ddp",
        action="store_true",
        help="Explicitly enable DDP (also auto-enabled when launched with torchrun).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
        help="Random seed for reproducible RMM/NM perturbations (default: 3407).",
    )
    parser.add_argument(
        "--non-deterministic",
        action="store_true",
        help="Disable cudnn.deterministic for slightly faster CUDA inference.",
    )
    parser.add_argument(
        "--msf",
        action="store_true",
        help="Force enable Multi-Scale & Flip inference.",
    )
    parser.add_argument(
        "--sliding",
        action="store_true",
        help="Enable sliding window inference.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for saving reports (default: <checkpoint_dir>/mmss_bench_results).",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["json", "md", "csv"],
        choices=["json", "md", "csv"],
        help="Output report formats (default: json md csv).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument(
        "--noise-scope", choices=("sample", "batch"), default="sample",
        help="NM: per-image CPU random draws (default) or legacy batch-wide device noise.",
    )
    parser.add_argument(
        "--nm-seeds", type=int, nargs="+",
        help="Repeat NM only, reporting mean and sample standard deviation over distinct seeds.",
    )
    return parser


def run_cli(argv: Optional[Sequence[str]] = None, default_modes: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    parser = build_arg_parser(default_modes=default_modes)
    args = parser.parse_args(argv)
    if args.nm_seeds:
        if not set(args.mode).intersection({"nm", "all"}):
            parser.error("--nm-seeds requires nm or all mode")
        if (len(args.nm_seeds) < 2 or len(set(args.nm_seeds)) != len(args.nm_seeds)
                or any(not 0 <= seed < 2**32 for seed in args.nm_seeds)):
            parser.error("--nm-seeds requires at least two unique unsigned 32-bit seeds")

    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    cfg = _load_yaml_config(args.cfg)
    device_str = args.device or cfg.get("DEVICE", "cuda")
    device, dist_info = init_distributed(device_str, use_ddp=True if args.ddp else None)

    try:
        set_reproducible_seed(args.seed, deterministic=not args.non_deterministic)
        eval_cfg = cfg["EVAL"]
        model_path = Path(args.model_path or eval_cfg["MODEL_PATH"])
        if args.model_name in PRESETS and not args.model_path and cfg["DATASET"]["NAME"] == "DELIVER":
            modals = args.modals or cfg["DATASET"]["MODALS"]
            if list(modals) != ["img", "depth", "event", "lidar"] or (
                args.backbone and args.backbone != PRESETS[args.model_name][0]
            ):
                parser.error("Official presets require B2 and img depth event lidar; pass --model-path for other weights.")
            # Only rank zero downloads; the report and checkpoint directories are shared.
            if dist_info.distributed:
                from torch import distributed as dist
                if not dist_info.is_main:
                    dist.barrier()
            model_path = official_checkpoint(args.model_name)
            if dist_info.distributed and dist_info.is_main:
                dist.barrier()
        batch_size = int(args.batch_size or eval_cfg.get("BATCH_SIZE", 1))
        num_workers = int(args.num_workers) if args.num_workers is not None else min(4, batch_size)
        msf_cfg = eval_cfg.get("MSF", {})
        msf_enable = bool(args.msf or msf_cfg.get("ENABLE", False))

        cases: List[Optional[str]] = list(args.cases) if args.cases else [None]
        output_dir = Path(args.output_dir) if args.output_dir else (model_path.parent / "mmss_bench_results")
        exp_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())

        reports: List[Dict[str, Any]] = []
        for case in cases:
            dataset, model, modals, model_name, backbone = _build_dataset_and_model(cfg, args, case)
            _load_checkpoint_into_model(model, model_path, is_main=dist_info.is_main)
            model = model.to(device)

            sampler = (
                DistributedSampler(dataset, num_replicas=dist_info.world_size, rank=dist_info.rank, shuffle=False)
                if dist_info.distributed
                else None
            )
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
                sampler=sampler,
            )

            evaluator = RobustnessEvaluator(
                model=model,
                dataloader=dataloader,
                device=device,
                modalities=modals,
                num_classes=dataset.n_classes,
                ignore_label=dataset.ignore_label,
                class_names=getattr(dataset, "CLASSES", None),
                model_name=model_name,
                dist_info=dist_info,
            )

            options = EvalOptions(
                modes=list(args.mode),
                rmm_ratios=list(args.rmm_ratios),
                nm_levels=list(args.nm_levels),
                failure_probs=list(args.failure_probs),
                seed=args.seed,
                nm_seeds=args.nm_seeds,
                noise_scope=args.noise_scope,
                deterministic=not args.non_deterministic,
                msf_enable=msf_enable,
                msf_scales=list(msf_cfg.get("SCALES", [0.5, 0.75, 1.0, 1.25, 1.5, 1.75])),
                msf_flip=bool(msf_cfg.get("FLIP", True)),
                sliding=bool(args.sliding),
                gaussian_exclude=list(args.gaussian_exclude),
                show_progress=not args.no_progress,
            )

            metadata = {
                "model_name": model_name,
                "backbone": backbone,
                "model_path": str(model_path),
                "dataset": cfg["DATASET"]["NAME"],
                "split": args.split,
                "case": case or "all",
                "num_images": len(dataset),
                "batch_size": batch_size,
                "config_path": str(args.cfg),
            }

            report = evaluator.run(options=options, metadata=metadata)
            reports.append(report)

            if dist_info.is_main:
                case_tag = case or "all"
                mode_tag = "_".join(report["metadata"]["modes"])
                prefix = f"eval_{model_name}_{case_tag}_{mode_tag}_{exp_time}"
                saved = save_report(report, output_dir=output_dir, prefix=prefix, formats=args.formats)
                print("\n" + render_markdown_report(report))
                for fmt, path in saved.items():
                    print(f"[MMSS-Bench] Saved {fmt.upper()} report -> {path}")

        return reports
    finally:
        cleanup_distributed()


def main() -> None:
    run_cli()


if __name__ == "__main__":
    main()
