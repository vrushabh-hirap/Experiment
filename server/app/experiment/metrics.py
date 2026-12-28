from __future__ import annotations

import hashlib
import json
import statistics
from typing import Any

from app.brain.context_builder import PROMPT_VERSION


def compute_config_hash(config_payload: dict[str, Any]) -> str:
    """Stable short SHA-256 hash of experiment configuration for reproducibility."""
    canonical = json.dumps(config_payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate repeated seeded runs grouped by (scenario, mode)."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        key = (str(run.get("scenario", "unknown")), str(run.get("mode", "full")))
        groups.setdefault(key, []).append(run)

    summary: dict[str, dict[str, Any]] = {}
    for (scenario, mode), items in sorted(groups.items()):
        n = max(1, len(items))
        hops = [
            int(t.get("hops", 0))
            for r in items
            for t in (r.get("knowledge_transfers") or [])
        ]
        confs = [
            float(t.get("confidence", 0.0))
            for r in items
            for t in (r.get("knowledge_transfers") or [])
        ]
        promises_created = sum(int(r.get("promises_created", 0)) for r in items)
        promises_fulfilled = sum(int(r.get("promises_fulfilled", 0)) for r in items)

        label = f"{scenario}:{mode}"
        summary[label] = {
            "scenario": scenario,
            "mode": mode,
            "runs": len(items),
            "seeds": [int(r.get("seed", 0)) for r in items],
            "pass_rate": round(sum(1 for r in items if r.get("passed")) / n, 4),
            "task_completion_rate": round(
                sum(1 for r in items if r.get("machine_working")) / n, 4
            ),
            "info_transfer_rate": round(
                sum(1 for r in items if r.get("knowledge_transfers")) / n, 4
            ),
            "cooperation_rate": round(
                promises_fulfilled / promises_created, 4
            )
            if promises_created > 0
            else 0.0,
            "mean_conversations": round(
                statistics.mean([int(r.get("conversations", 0)) for r in items]), 2
            ),
            "mean_hearsay_memories": round(
                statistics.mean([int(r.get("hearsay_memories", 0)) for r in items]), 2
            ),
            "mean_knowledge_rows": round(
                statistics.mean([int(r.get("knowledge_rows", 0)) for r in items]), 2
            ),
            "mean_events": round(
                statistics.mean([int(r.get("event_count", 0)) for r in items]), 2
            ),
            "mean_hops": round(statistics.mean(hops), 2) if hops else 0.0,
            "max_hops": max(hops) if hops else 0,
            "mean_confidence": round(statistics.mean(confs), 4) if confs else 0.0,
            "mean_promises_created": round(promises_created / n, 2),
            "mean_promises_fulfilled": round(promises_fulfilled / n, 2),
            "mean_promises_broken": round(
                statistics.mean([int(r.get("promises_broken", 0)) for r in items]), 2
            ),
        }
    return summary


def build_experiment_bundle(
    *,
    runs: list[dict[str, Any]],
    seeds: list[int],
    modes: list[str],
    scenarios: list[str],
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config_payload = {
        "prompt_version": PROMPT_VERSION,
        "scenarios": sorted(scenarios),
        "modes": list(modes),
        "seeds": list(seeds),
        **(extra_config or {}),
    }
    return {
        "metadata": {
            "prompt_version": PROMPT_VERSION,
            "config_hash": compute_config_hash(config_payload),
            "config": config_payload,
            "total_runs": len(runs),
        },
        "summary": summarize_runs(runs),
        "runs": runs,
    }
