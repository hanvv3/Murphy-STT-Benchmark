from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def generate_markdown_report(results: list[dict[str, Any]]) -> str:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        grouped[row["model_id"]].append(row)

    lines = ["# STT Benchmark Report", ""]
    lines.append("| Model | Samples | Avg Raw WER | Avg Norm WER | Avg CER | Avg Latency (s) | Avg RTF |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for model_id, rows in sorted(grouped.items()):
        metrics_rows = [row.get("metrics") or {} for row in rows]
        avg_raw_wer = _avg(metric.get("raw_wer") for metric in metrics_rows)
        avg_norm_wer = _avg(metric.get("normalized_wer") for metric in metrics_rows)
        avg_cer = _avg(metric.get("raw_cer") for metric in metrics_rows)
        avg_latency = _avg(row.get("latency_s") for row in rows)
        avg_rtf = _avg(row.get("real_time_factor") for row in rows)
        lines.append(
            f"| {model_id} | {len(rows)} | {_fmt(avg_raw_wer)} | {_fmt(avg_norm_wer)} | "
            f"{_fmt(avg_cer)} | {_fmt(avg_latency)} | {_fmt(avg_rtf)} |"
        )

    lines.append("")
    return "\n".join(lines)


def report_from_results_file(results_path: str | Path) -> str:
    rows = [
        json.loads(line)
        for line in Path(results_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return generate_markdown_report(rows)


def _avg(values) -> float | None:
    numeric = [float(value) for value in values if value is not None]
    return mean(numeric) if numeric else None


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"
