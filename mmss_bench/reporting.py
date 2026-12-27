"""Multi-format report export (Markdown, CSV, JSON, Console Table) for MMSS-Bench."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Union


def _format_table_fallback(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Render a clean Markdown pipe table without requiring external dependencies."""
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(str(h)) for h in headers]
    for row in str_rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(values: Sequence[str]) -> str:
        padded = [val.ljust(widths[i]) for i, val in enumerate(values)]
        return "| " + " | ".join(padded) + " |"

    lines = [
        _fmt_row([str(h) for h in headers]),
        "| " + " | ".join("-" * w for w in widths) + " |",
    ]
    lines.extend(_fmt_row(row) for row in str_rows)
    return "\n".join(lines)


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a complete benchmark report dict to Markdown."""
    meta = report.get("metadata", {})
    lines: List[str] = [
        "# MMSS-Bench Evaluation Report",
        "",
        f"- **Model**: `{meta.get('model_name', 'unknown')}` (`{meta.get('backbone', 'unknown')}`)",
        f"- **Checkpoint**: `{meta.get('model_path', 'N/A')}`",
        f"- **Dataset**: `{meta.get('dataset', 'unknown')}` (split=`{meta.get('split', 'val')}`, case=`{meta.get('case', 'all')}`, images=`{meta.get('num_images', 0)}`)",
        f"- **Modalities**: `{meta.get('modalities', [])}`",
        f"- **Seed**: `{meta.get('seed', 3407)}` | **Timestamp**: `{meta.get('timestamp', '')}`",
        "",
    ]

    scenarios = report.get("scenarios", {})

    if "clean" in scenarios:
        clean = scenarios["clean"]
        lines.extend(
            [
                "## Clean Evaluation",
                "",
                _format_table_fallback(
                    ["mIoU", "mF1", "mAcc"],
                    [[f"{clean['miou']:.2f}", f"{clean['mf1']:.2f}", f"{clean['macc']:.2f}"]],
                ),
                "",
            ]
        )

    if "emm" in scenarios:
        emm = scenarios["emm"]
        lines.extend(["## EMM (Entire-Missing Modality)", ""])
        rows = []
        for combo_key, metrics in emm["combinations"].items():
            rows.append([combo_key, f"{metrics['miou']:.2f}", f"{metrics['mf1']:.2f}", f"{metrics['macc']:.2f}"])
        mean = emm["summary"]["mean"]
        rows.append(["**Mean (mIoU_Avg_EMM)**", f"**{mean['miou']:.2f}**", f"**{mean['mf1']:.2f}**", f"**{mean['macc']:.2f}**"])
        for p_key, exp in emm["summary"]["expectation"].items():
            rows.append([f"**Expectation ({p_key})**", f"**{exp['miou']:.2f}**", f"**{exp['mf1']:.2f}**", f"**{exp['macc']:.2f}**"])
        lines.append(_format_table_fallback(["Missing Modalities", "mIoU", "mF1", "mAcc"], rows))
        lines.append("")

    if "rmm" in scenarios:
        lines.extend(["## RMM (Random-Missing Modality)", ""])
        for ratio_key, rmm_data in scenarios["rmm"].items():
            lines.extend([f"### RMM ({ratio_key})", ""])
            rows = []
            for combo_key, metrics in rmm_data["combinations"].items():
                rows.append([combo_key, f"{metrics['miou']:.2f}", f"{metrics['mf1']:.2f}", f"{metrics['macc']:.2f}"])
            mean = rmm_data["summary"]["mean"]
            rows.append(["**Mean (mIoU_Avg_RMM)**", f"**{mean['miou']:.2f}**", f"**{mean['mf1']:.2f}**", f"**{mean['macc']:.2f}**"])
            for p_key, exp in rmm_data["summary"]["expectation"].items():
                rows.append([f"**Expectation ({p_key})**", f"**{exp['miou']:.2f}**", f"**{exp['mf1']:.2f}**", f"**{exp['macc']:.2f}**"])
            lines.append(_format_table_fallback(["Corrupted Modalities", "mIoU", "mF1", "mAcc"], rows))
            lines.append("")

    if "nm" in scenarios:
        lines.extend(["## NM (Noisy Modality)", ""])
        if "noise_scope" in report["metadata"]:
            lines.extend([f"Noise scope: `{report['metadata']['noise_scope']}`", ""])
        if report["metadata"].get("nm_seeds"):
            seeds = report["metadata"]["nm_seeds"]
            lines.append(f"Mean over NM seeds: {seeds} (overrides base seed for NM).")
            lines.append("")
            for level, data in scenarios["nm"].items():
                lines.append(f"- {level} mIoU: {data['miou']:.3f} ± {data['sample_std']['miou']:.3f} (sample SD)")
            lines.append("")
        summary_rows = []
        for level_name, nm_data in scenarios["nm"].items():
            summary_rows.append(
                [
                    level_name,
                    nm_data["density"],
                    nm_data["std"],
                    f"{nm_data['miou']:.2f}",
                    f"{nm_data['mf1']:.2f}",
                    f"{nm_data['macc']:.2f}",
                ]
            )
        lines.append(
            _format_table_fallback(
                ["Level", "S&P Density", "Gaussian Std", "mIoU", "mF1", "mAcc"],
                summary_rows,
            )
        )
        lines.append("")

        for level_name, nm_data in scenarios["nm"].items():
            per_class = nm_data.get("per_class", [])
            if per_class:
                lines.extend([f"### NM Per-Class ({level_name})", ""])
                c_rows = [
                    [item["class"], f"{item['iou']:.2f}", f"{item['f1']:.2f}", f"{item['acc']:.2f}"]
                    for item in per_class
                ]
                c_rows.append(
                    ["**Mean**", f"**{nm_data['miou']:.2f}**", f"**{nm_data['mf1']:.2f}**", f"**{nm_data['macc']:.2f}**"]
                )
                lines.append(_format_table_fallback(["Class", "IoU", "F1", "Acc"], c_rows))
                lines.append("")

    return "\n".join(lines).strip() + "\n"


def flatten_report_rows(report: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Flatten report into structured rows for CSV export."""
    rows: List[Dict[str, Any]] = []
    scenarios = report.get("scenarios", {})

    if "clean" in scenarios:
        c = scenarios["clean"]
        rows.append(
            {
                "scenario": "clean",
                "setting": "full",
                "entry": "Mean",
                "miou": c["miou"],
                "mf1": c["mf1"],
                "macc": c["macc"],
            }
        )

    if "emm" in scenarios:
        emm = scenarios["emm"]
        for combo_key, m in emm["combinations"].items():
            rows.append(
                {
                    "scenario": "emm",
                    "setting": "all",
                    "entry": combo_key,
                    "miou": m["miou"],
                    "mf1": m["mf1"],
                    "macc": m["macc"],
                }
            )
        mean = emm["summary"]["mean"]
        rows.append({"scenario": "emm", "setting": "summary", "entry": "Mean", **mean})
        for p_key, exp in emm["summary"]["expectation"].items():
            rows.append(
                {
                    "scenario": "emm",
                    "setting": "summary",
                    "entry": f"Expectation_{p_key}",
                    "miou": exp["miou"],
                    "mf1": exp["mf1"],
                    "macc": exp["macc"],
                }
            )

    if "rmm" in scenarios:
        for ratio_key, rmm_data in scenarios["rmm"].items():
            for combo_key, m in rmm_data["combinations"].items():
                rows.append(
                    {
                        "scenario": "rmm",
                        "setting": ratio_key,
                        "entry": combo_key,
                        "miou": m["miou"],
                        "mf1": m["mf1"],
                        "macc": m["macc"],
                    }
                )
            mean = rmm_data["summary"]["mean"]
            rows.append({"scenario": "rmm", "setting": ratio_key, "entry": "Mean", **mean})
            for p_key, exp in rmm_data["summary"]["expectation"].items():
                rows.append(
                    {
                        "scenario": "rmm",
                        "setting": ratio_key,
                        "entry": f"Expectation_{p_key}",
                        "miou": exp["miou"],
                        "mf1": exp["mf1"],
                        "macc": exp["macc"],
                    }
                )

    if "nm" in scenarios:
        for level_name, nm_data in scenarios["nm"].items():
            rows.append(
                {
                    "scenario": "nm",
                    "setting": f"{level_name}(d={nm_data['density']},std={nm_data['std']})",
                    "entry": "Mean",
                    "miou": nm_data["miou"],
                    "mf1": nm_data["mf1"],
                    "macc": nm_data["macc"],
                }
            )
            if "by_seed" in nm_data:
                for seed, scores in nm_data["by_seed"].items():
                    rows.append({"scenario": "nm", "setting": level_name, "entry": f"seed={seed}", **scores})
                rows.append({"scenario": "nm", "setting": level_name, "entry": "sample SD", **nm_data["sample_std"]})
            for item in nm_data.get("per_class", []):
                rows.append(
                    {
                        "scenario": "nm",
                        "setting": f"{level_name}(d={nm_data['density']},std={nm_data['std']})",
                        "entry": item["class"],
                        "miou": item["iou"],
                        "mf1": item["f1"],
                        "macc": item["acc"],
                    }
                )

    return rows


def save_report(
    report: Mapping[str, Any],
    output_dir: Union[str, Path],
    prefix: str = "mmss_eval",
    formats: Sequence[str] = ("json", "md", "csv"),
) -> Dict[str, Path]:
    """Save report artifacts in requested formats (json, md, csv)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    fmt_set = {f.strip().lower() for f in formats}

    if "json" in fmt_set:
        json_path = out_dir / f"{prefix}.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        saved["json"] = json_path

    if "md" in fmt_set or "markdown" in fmt_set:
        md_path = out_dir / f"{prefix}.md"
        md_path.write_text(render_markdown_report(report), encoding="utf-8")
        saved["md"] = md_path

    if "csv" in fmt_set:
        csv_path = out_dir / f"{prefix}.csv"
        rows = flatten_report_rows(report)
        fieldnames = ["scenario", "setting", "entry", "miou", "mf1", "macc"]
        if "noise_scope" in report["metadata"]:
            fieldnames.append("noise_scope")
            for row in rows:
                if row["scenario"] == "nm":
                    row["noise_scope"] = report["metadata"]["noise_scope"]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        saved["csv"] = csv_path

    return saved
