"""Distributed (DDP) helpers and unified robustness evaluation engine."""

from __future__ import annotations

import datetime
import math
import os
import random
import time
import statistics
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .metrics_summary import compute_emm_rmm_summary, format_combination_key
from .perturbations import (
    NM_PRESETS,
    apply_emm,
    apply_nm,
    apply_rmm,
    enumerate_missing_combinations,
    normalize_modality_name,
    resolve_nm_level,
)


@dataclass
class DistInfo:
    distributed: bool = False
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(device_arg: str = "cuda", use_ddp: Optional[bool] = None) -> Tuple[Any, DistInfo]:
    """Initialize single-GPU/CPU or torchrun/SLURM DDP runtime cleanly."""
    import torch
    from torch import distributed as dist

    env_ddp = ("RANK" in os.environ and "WORLD_SIZE" in os.environ) or (
        "SLURM_PROCID" in os.environ and "WORLD_SIZE" in os.environ
    )
    should_ddp = env_ddp if use_ddp is None else bool(use_ddp)

    if should_ddp and not dist.is_initialized():
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
        elif "SLURM_PROCID" in os.environ and "WORLD_SIZE" in os.environ:
            rank = int(os.environ["SLURM_PROCID"])
            world_size = int(os.environ["WORLD_SIZE"])
            gpus_per_node = int(os.environ.get("SLURM_GPUS_ON_NODE", 1))
            local_rank = rank % max(gpus_per_node, 1)
        else:
            rank, local_rank, world_size = 0, 0, 1

        if world_size > 1:
            use_cuda = torch.cuda.is_available() and device_arg != "cpu"
            backend = "nccl" if (use_cuda and os.name != "nt") else "gloo"
            if use_cuda:
                torch.cuda.set_device(local_rank)
                device = torch.device(f"cuda:{local_rank}")
            else:
                device = torch.device("cpu")
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                world_size=world_size,
                rank=rank,
                timeout=datetime.timedelta(seconds=7200),
            )
            dist.barrier()
            return device, DistInfo(distributed=True, rank=rank, local_rank=local_rank, world_size=world_size)

    if device_arg == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu"), DistInfo()
    return torch.device(device_arg), DistInfo()


def cleanup_distributed() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def set_reproducible_seed(seed: int = 3407, deterministic: bool = True) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible evaluation."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def extract_logits(outputs: Any, model_name: str = "") -> Any:
    """Normalize outputs from different MMSS architectures (tensor / list / tuple / dict)."""
    import torch

    if isinstance(outputs, dict):
        for key in ("out", "logits", "pred", "seg"):
            if key in outputs:
                outputs = outputs[key]
                break

    if isinstance(outputs, (list, tuple)):
        # Models like GeminiFusion return a list of stage predictions where the last is final logits
        outputs = outputs[-1]

    if not isinstance(outputs, torch.Tensor):
        raise TypeError(
            f"Unsupported model output type {type(outputs)} for model '{model_name}'. Expected Tensor."
        )
    return outputs


def _pad_image(img, target_size: Tuple[int, int]):
    from torch.nn import functional as F

    rows_to_pad = max(target_size[0] - img.shape[2], 0)
    cols_to_pad = max(target_size[1] - img.shape[3], 0)
    return F.pad(img, (0, cols_to_pad, 0, rows_to_pad), "constant", 0)


def sliding_predict(model, images: Sequence, num_classes: int, model_name: str = "", flip: bool = True):
    import torch

    image_size = images[0].shape
    device = images[0].device
    tile_size = (int(math.ceil(image_size[2])), int(math.ceil(image_size[3])))
    overlap = 1.0 / 3.0
    stride = math.ceil(tile_size[0] * (1.0 - overlap))

    num_rows = int(math.ceil((image_size[2] - tile_size[0]) / stride) + 1)
    num_cols = int(math.ceil((image_size[3] - tile_size[1]) / stride) + 1)
    total_predictions = torch.zeros((num_classes, image_size[2], image_size[3]), device=device)
    count_predictions = torch.zeros((image_size[2], image_size[3]), device=device)

    for row in range(num_rows):
        for col in range(num_cols):
            x_min, y_min = int(col * stride), int(row * stride)
            x_max = min(x_min + tile_size[1], image_size[3])
            y_max = min(y_min + tile_size[0], image_size[2])

            crop = [modal[:, :, y_min:y_max, x_min:x_max] for modal in images]
            padded = [_pad_image(modal, tile_size) for modal in crop]
            pred = extract_logits(model(padded), model_name)
            if flip:
                flipped = [m.flip(-1) for m in padded]
                pred = pred + extract_logits(model(flipped), model_name).flip(-1)
            pred = pred[:, :, : crop[0].shape[2], : crop[0].shape[3]]
            count_predictions[y_min:y_max, x_min:x_max] += 1
            total_predictions[:, y_min:y_max, x_min:x_max] += pred.squeeze(0)

    return total_predictions.unsqueeze(0)


def predict_msf(model, images: Sequence, target_hw: Tuple[int, int], num_classes: int, scales: Sequence[float], flip: bool, model_name: str = ""):
    import torch
    from torch.nn import functional as F

    B = images[0].shape[0]
    H, W = target_hw
    device = images[0].device
    scaled_logits = torch.zeros(B, num_classes, H, W, device=device)

    for scale in scales:
        new_h = int(math.ceil(int(scale * H) / 32)) * 32
        new_w = int(math.ceil(int(scale * W) / 32)) * 32
        scaled_imgs = [
            F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=True)
            for img in images
        ]
        logits = extract_logits(model(scaled_imgs), model_name)
        logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=True)
        scaled_logits += logits.softmax(dim=1)

        if flip:
            flipped_imgs = [torch.flip(img, dims=(3,)) for img in scaled_imgs]
            logits = extract_logits(model(flipped_imgs), model_name)
            logits = torch.flip(logits, dims=(3,))
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=True)
            scaled_logits += logits.softmax(dim=1)

    return scaled_logits


@dataclass
class EvalOptions:
    modes: List[str] = field(default_factory=lambda: ["emm"])
    rmm_ratios: List[float] = field(default_factory=lambda: [0.75, 0.5, 0.25])
    nm_levels: List[str] = field(default_factory=lambda: ["low", "mid", "high"])
    failure_probs: List[float] = field(default_factory=lambda: [0.2, 0.1, 0.05])
    seed: int = 3407
    deterministic: bool = True
    msf_enable: bool = False
    msf_scales: List[float] = field(default_factory=lambda: [0.5, 0.75, 1.0, 1.25, 1.5, 1.75])
    msf_flip: bool = True
    sliding: bool = False
    gaussian_exclude: List[str] = field(default_factory=lambda: ["E"])
    show_progress: bool = True
    nm_seeds: Optional[List[int]] = None
    noise_scope: str = "sample"


def summarize_nm_runs(runs):
    """Average per-seed metrics, not confusion matrices; preserve individual scores."""
    summary = {}
    for level, first in next(iter(runs.values())).items():
        metrics = ("miou", "mf1", "macc")
        scores = {str(seed): {k: run[level][k] for k in metrics} for seed, run in runs.items()}
        classes = []
        for idx, item in enumerate(first["per_class"]):
            row = {"class": item["class"]}
            for key in ("iou", "f1", "acc"):
                row[key] = statistics.mean(r[level]["per_class"][idx][key] for r in runs.values())
            classes.append(row)
        summary[level] = {
            "density": first["density"], "std": first["std"],
            **{k: statistics.mean(v[k] for v in scores.values()) for k in metrics},
            "sample_std": {k: statistics.stdev(v[k] for v in scores.values()) for k in metrics},
            "by_seed": scores, "per_class": classes,
        }
    return summary


class RobustnessEvaluator:
    """Unified evaluator supporting Clean, EMM, RMM, and NM with DDP & reproducibility."""

    def __init__(
        self,
        model,
        dataloader,
        device,
        modalities: Sequence[str],
        num_classes: int,
        ignore_label: int = 255,
        class_names: Optional[Sequence[str]] = None,
        model_name: str = "",
        dist_info: Optional[DistInfo] = None,
    ) -> None:
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.raw_modalities = list(modalities)
        self.modalities = [normalize_modality_name(m) for m in modalities]
        self.num_classes = int(num_classes)
        self.ignore_label = int(ignore_label)
        self.class_names = (
            list(class_names) if class_names is not None else [f"Class_{i}" for i in range(self.num_classes)]
        )
        self.model_name = model_name
        self.dist_info = dist_info or DistInfo()

    def _run_pass(
        self,
        perturb_fn: Optional[Callable[[List[Any], int], List[Any]]] = None,
        desc: str = "Evaluating",
        options: Optional[EvalOptions] = None,
    ) -> Dict[str, Any]:
        import torch
        from tqdm import tqdm
        from semseg.metrics import Metrics

        opts = options or EvalOptions()
        self.model.eval()
        metrics = Metrics(self.num_classes, self.ignore_label, self.device)

        iterator = self.dataloader
        if not opts.show_progress and self.dist_info.is_main:
            print(f"[MMSS-Bench] {desc}", flush=True)
        if opts.show_progress and self.dist_info.is_main:
            iterator = tqdm(self.dataloader, desc=desc, leave=False)

        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(iterator):
                images = [x.to(self.device, non_blocking=True) for x in images]
                labels = labels.to(self.device, non_blocking=True)

                if perturb_fn is not None:
                    # Combine rank and batch index so DDP shards get deterministic, distinct noise
                    sample_seed_offset = self.dist_info.rank * 1_000_003 + batch_idx * 97
                    images = perturb_fn(images, sample_seed_offset)

                if opts.msf_enable:
                    preds = predict_msf(
                        self.model,
                        images,
                        target_hw=(labels.shape[-2], labels.shape[-1]),
                        num_classes=self.num_classes,
                        scales=opts.msf_scales,
                        flip=opts.msf_flip,
                        model_name=self.model_name,
                    )
                elif opts.sliding:
                    preds = sliding_predict(
                        self.model,
                        images,
                        num_classes=self.num_classes,
                        model_name=self.model_name,
                    )
                else:
                    preds = extract_logits(self.model(images), self.model_name)

                metrics.update(preds, labels)

        if self.dist_info.distributed:
            metrics.sync()

        ious, miou = metrics.compute_iou()
        acc, macc = metrics.compute_pixel_acc()
        f1, mf1 = metrics.compute_f1()

        per_class = [
            {
                "class": self.class_names[i] if i < len(self.class_names) else f"Class_{i}",
                "iou": float(ious[i]),
                "f1": float(f1[i]),
                "acc": float(acc[i]),
            }
            for i in range(len(ious))
        ]
        return {
            "miou": float(miou),
            "mf1": float(mf1),
            "macc": float(macc),
            "ious": [float(v) for v in ious],
            "f1": [float(v) for v in f1],
            "acc": [float(v) for v in acc],
            "per_class": per_class,
        }

    def evaluate_clean(self, options: Optional[EvalOptions] = None) -> Dict[str, Any]:
        return self._run_pass(perturb_fn=None, desc="Clean", options=options)

    def evaluate_emm(self, options: Optional[EvalOptions] = None) -> Dict[str, Any]:
        opts = options or EvalOptions()
        combos = enumerate_missing_combinations(self.modalities, include_all_missing=False)
        raw_results: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        formatted_results: Dict[str, Dict[str, Any]] = {}

        for combo in combos:
            combo_label = format_combination_key(combo)

            def _perturb(images, _offset, _combo=combo):
                return apply_emm(images, self.modalities, _combo)

            res = self._run_pass(
                perturb_fn=_perturb if combo else None,
                desc=f"EMM [{combo_label}]",
                options=opts,
            )
            raw_results[combo] = res
            formatted_results[combo_label] = {
                "missing": list(combo),
                "miou": res["miou"],
                "mf1": res["mf1"],
                "macc": res["macc"],
            }

        summary = compute_emm_rmm_summary(
            raw_results,
            num_modalities=len(self.modalities),
            failure_probs=opts.failure_probs,
        )
        return {
            "modalities": self.modalities,
            "combinations": formatted_results,
            "summary": summary,
        }

    def evaluate_rmm(self, options: Optional[EvalOptions] = None) -> Dict[str, Any]:
        opts = options or EvalOptions()
        combos = enumerate_missing_combinations(self.modalities, include_all_missing=False)
        all_ratio_results: Dict[str, Any] = {}

        for ratio_idx, ratio in enumerate(opts.rmm_ratios):
            raw_results: Dict[Tuple[str, ...], Dict[str, Any]] = {}
            formatted_results: Dict[str, Dict[str, Any]] = {}

            for combo_idx, combo in enumerate(combos):
                combo_label = format_combination_key(combo)
                combo_base_seed = opts.seed + ratio_idx * 100_000 + combo_idx * 1_000

                def _perturb(images, offset, _combo=combo, _r=ratio, _base=combo_base_seed):
                    return apply_rmm(
                        images,
                        self.modalities,
                        _combo,
                        ratio=_r,
                        seed=_base + offset,
                    )

                res = self._run_pass(
                    perturb_fn=_perturb if combo else None,
                    desc=f"RMM (r={ratio:g}) [{combo_label}]",
                    options=opts,
                )
                raw_results[combo] = res
                formatted_results[combo_label] = {
                    "missing": list(combo),
                    "miou": res["miou"],
                    "mf1": res["mf1"],
                    "macc": res["macc"],
                }

            summary = compute_emm_rmm_summary(
                raw_results,
                num_modalities=len(self.modalities),
                failure_probs=opts.failure_probs,
            )
            all_ratio_results[f"r={ratio:g}"] = {
                "ratio": float(ratio),
                "modalities": self.modalities,
                "combinations": formatted_results,
                "summary": summary,
            }

        return all_ratio_results

    def evaluate_nm(self, options: Optional[EvalOptions] = None) -> Dict[str, Any]:
        opts = options or EvalOptions()
        if opts.nm_seeds is not None:
            if len(set(opts.nm_seeds)) != len(opts.nm_seeds) or len(opts.nm_seeds) < 2:
                raise ValueError("Provide at least two distinct NM seeds without duplicates")
            runs = {}
            for seed in opts.nm_seeds:
                set_reproducible_seed(seed, deterministic=opts.deterministic)
                runs[seed] = self.evaluate_nm(replace(opts, seed=seed, nm_seeds=None))
                if self.dist_info.is_main:
                    scores = {k: v["miou"] for k, v in runs[seed].items()}
                    print(f"NM seed={seed}: {scores}", flush=True)
            return summarize_nm_runs(runs)
        nm_results: Dict[str, Any] = {}

        for level_idx, raw_level in enumerate(opts.nm_levels):
            level_name, density, std = resolve_nm_level(raw_level)
            generator = None
            if opts.noise_scope == "sample":
                import torch

                # A dedicated stream per level survives batch boundaries and is
                # independent of DataLoader worker creation and level selection.
                level_idx = list(NM_PRESETS).index(level_name)
                generator = torch.Generator(device="cpu")
            level_base_seed = opts.seed + 500_000 + level_idx * 100_000
            if generator is not None:
                generator.manual_seed(level_base_seed + self.dist_info.rank * 1_000_003)

            def _perturb(images, offset, _d=density, _s=std, _base=level_base_seed):
                return apply_nm(
                    images,
                    self.modalities,
                    density=_d,
                    std=_s,
                    gaussian_exclude=opts.gaussian_exclude,
                    seed=_base + offset if generator is None else None,
                    noise_scope=opts.noise_scope,
                    generator=generator,
                )

            res = self._run_pass(
                perturb_fn=_perturb,
                desc=f"NM [{level_name}: d={density}, std={std}]",
                options=opts,
            )
            nm_results[level_name] = {
                "density": density,
                "std": std,
                "miou": res["miou"],
                "mf1": res["mf1"],
                "macc": res["macc"],
                "per_class": res["per_class"],
            }

        return nm_results

    def run(self, options: EvalOptions, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run all requested modes and return a unified structured report."""
        set_reproducible_seed(options.seed, deterministic=options.deterministic)

        requested = []
        for mode in options.modes:
            m = mode.strip().lower()
            if m == "all":
                for sub in ("emm", "rmm", "nm"):
                    if sub not in requested:
                        requested.append(sub)
            elif m in ("clean", "emm", "rmm", "nm"):
                if m not in requested:
                    requested.append(m)
            else:
                raise ValueError(f"Unsupported mode '{mode}'. Expected one of: clean, emm, rmm, nm, all.")

        scenarios: Dict[str, Any] = {}
        t0 = time.perf_counter()

        if "clean" in requested:
            scenarios["clean"] = self.evaluate_clean(options)
        if "emm" in requested:
            scenarios["emm"] = self.evaluate_emm(options)
        if "rmm" in requested:
            scenarios["rmm"] = self.evaluate_rmm(options)
        if "nm" in requested:
            scenarios["nm"] = self.evaluate_nm(options)

        elapsed_sec = round(time.perf_counter() - t0, 2)
        report_meta = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "elapsed_seconds": elapsed_sec,
            "seed": options.seed,
            "deterministic": options.deterministic,
            "modalities": self.modalities,
            "raw_modalities": self.raw_modalities,
            "world_size": self.dist_info.world_size,
            "modes": requested,
        }
        if "nm" in requested:
            report_meta["noise_scope"] = options.noise_scope
            report_meta["gaussian_exclude"] = list(options.gaussian_exclude)
        if options.nm_seeds and "nm" in requested:
            report_meta["nm_seeds"] = options.nm_seeds
        if metadata:
            report_meta.update(metadata)

        return {
            "metadata": report_meta,
            "scenarios": scenarios,
        }
