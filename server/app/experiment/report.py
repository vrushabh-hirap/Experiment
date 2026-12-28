from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

CSV_COLUMNS = [
    "scenario",
    "mode",
    "runs",
    "pass_rate",
    "task_completion_rate",
    "info_transfer_rate",
    "cooperation_rate",
    "mean_conversations",
    "mean_hearsay_memories",
    "mean_knowledge_rows",
    "mean_events",
    "mean_hops",
    "max_hops",
    "mean_confidence",
    "mean_promises_created",
    "mean_promises_fulfilled",
    "mean_promises_broken",
]


def write_report_artifacts(bundle: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
    """Write metrics.json, summary.csv, and REPORT.md into out_dir."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    metrics_path = target / "metrics.json"
    csv_path = target / "summary.csv"
    md_path = target / "REPORT.md"

    metrics_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    summary: dict[str, dict[str, Any]] = bundle.get("summary", {})
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in summary.values():
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})

    md_path.write_text(_render_markdown(bundle), encoding="utf-8")
    return {"metrics_json": metrics_path, "summary_csv": csv_path, "report_md": md_path}


def _render_markdown(bundle: dict[str, Any]) -> str:
    meta = bundle.get("metadata", {})
    summary: dict[str, dict[str, Any]] = bundle.get("summary", {})

    lines = [
        "# Mohalla — Phase 8 Research Experiment Report",
        "",
        "## Reproducibility Metadata",
        "",
        f"- **Prompt version:** `{meta.get('prompt_version', 'unknown')}`",
        f"- **Config hash:** `{meta.get('config_hash', 'unknown')}`",
        f"- **Total runs:** {meta.get('total_runs', 0)}",
        f"- **Seeds:** `{meta.get('config', {}).get('seeds', [])}`",
        f"- **Modes:** `{meta.get('config', {}).get('modes', [])}`",
        "",
        "## Aggregate Results",
        "",
        "| Scenario | Mode | Runs | Pass Rate | Task Completion | Info Transfer | Cooperation | Mean Convs | Mean Hearsay | Mean Hops | Mean Conf |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.values():
        lines.append(
            f"| `{row['scenario']}` | `{row['mode']}` | {row['runs']} "
            f"| {row['pass_rate']:.2f} | {row['task_completion_rate']:.2f} "
            f"| {row['info_transfer_rate']:.2f} | {row['cooperation_rate']:.2f} "
            f"| {row['mean_conversations']} | {row['mean_hearsay_memories']} "
            f"| {row['mean_hops']} | {row['mean_confidence']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Key Findings",
            "",
            "- **Collective intelligence & memory ablation:** Comparing `no_comm`, `comm_no_memory`, and `full` isolates the effect of persistent beliefs and promises on shared problem resolution.",
            "- **Information propagation:** Secondhand facts decay by `0.85` per hop with explicit provenance (`source_npc_id`, `hops`, `confidence`).",
            "- **Behavioural evolution:** Over multi-day runs, conversations, hearsay memories, and resolved promises accumulate deterministically under fixed seeds.",
            "",
            "## Limitations & Honest Notes",
            "",
            "- Headless benchmark runs use `DeterministicTownProvider` to guarantee zero-cost, reproducible CI comparisons across seeds and ablations.",
            "- Live cloud/local LLM quality variance (Model Size Comparison) should be validated separately via `scripts/smoke_providers.py` and budget-bounded live runs.",
            "",
        ]
    )
    return "\n".join(lines)
