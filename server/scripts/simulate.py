"""Headless Phase 4 scenario runner.

Usage:
    python scripts/simulate.py --scenario broken_machine --days 2 --seed 42
    python scripts/simulate.py --scenario broken_machine --days 2 --seed 42 --mode all --runs 10
    python scripts/simulate.py --scenario player_engineer_rumor --mode full
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.experiment.harness import MODE_SETTINGS, run_scenario


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Mohalla Phase 4 headless scenarios.")
    parser.add_argument("--scenario", default="broken_machine", help="Scenario name or YAML path.")
    parser.add_argument("--days", type=int, default=None, help="Override scenario duration in sim days.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--mode",
        choices=["full", "no_comm", "comm_no_memory", "all"],
        default="full",
        help="Communication/memory configuration (all = compare the three ablations).",
    )
    parser.add_argument("--runs", type=int, default=1, help="Number of seeded runs per mode.")
    parser.add_argument("--out", default=None, help="Optional path to write JSON results.")
    parser.add_argument("--quiet", action="store_true", help="Only write JSON output.")
    return parser.parse_args()


async def _main() -> int:
    args = _parse_args()
    modes = ["no_comm", "comm_no_memory", "full"] if args.mode == "all" else [args.mode]
    runs = max(1, int(args.runs))
    all_runs: list[dict] = []
    for mode in modes:
        for offset in range(runs):
            seed = int(args.seed) + offset
            result = await run_scenario(
                args.scenario,
                days=args.days,
                seed=seed,
                mode=mode,
            )
            all_runs.append(result)

    comparison: dict[str, dict] = {}
    for mode in modes:
        mode_runs = [r for r in all_runs if r["mode"] == mode]
        comparison[mode] = {
            "runs": len(mode_runs),
            "passed_assertions": sum(1 for r in mode_runs if r["passed"]),
            "resolution_rate": round(
                sum(1 for r in mode_runs if r["machine_working"]) / max(1, len(mode_runs)), 4
            ),
            "info_transfer_rate": round(
                sum(1 for r in mode_runs if r["knowledge_transfers"]) / max(1, len(mode_runs)), 4
            ),
            "mean_conversations": round(
                statistics.mean([r["conversations"] for r in mode_runs]), 2
            ),
            "mean_promises_created": round(
                statistics.mean([r["promises_created"] for r in mode_runs]), 2
            ),
            "mean_promises_fulfilled": round(
                statistics.mean([r["promises_fulfilled"] for r in mode_runs]), 2
            ),
        }

    output = {
        "scenario": all_runs[0]["scenario"] if all_runs else args.scenario,
        "days": args.days if args.days is not None else (all_runs[0]["days"] if all_runs else None),
        "seed": args.seed,
        "runs": runs,
        "modes": modes,
        "comparison": comparison,
        "results": all_runs,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(output, indent=2), encoding="utf-8")
    if not args.quiet:
        print(json.dumps(output, indent=2))
    if args.mode != "all":
        return 0 if all(r["passed"] for r in all_runs) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
