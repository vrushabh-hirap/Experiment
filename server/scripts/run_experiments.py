"""Phase 8 reproducible research experiment pack runner.

Usage:
    python scripts/run_experiments.py --runs 3 --seed 42
    python scripts/run_experiments.py --scenarios broken_machine memory_ablation --mode all --runs 3 --out reports/latest
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import SERVER_ROOT
from app.experiment.harness import run_scenario
from app.experiment.metrics import build_experiment_bundle
from app.experiment.report import write_report_artifacts

DEFAULT_SCENARIOS = [
    "independent_intelligence",
    "broken_machine",
    "player_engineer_rumor",
    "behavioural_evolution",
    "memory_ablation",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Mohalla Phase 8 research experiment pack.")
    parser.add_argument("--scenarios", nargs="+", default=DEFAULT_SCENARIOS)
    parser.add_argument(
        "--mode",
        choices=["full", "all"],
        default="all",
        help="Run 'full' only or all three ablations (no_comm, comm_no_memory, full).",
    )
    parser.add_argument("--runs", type=int, default=2, help="Number of seeded runs per scenario/mode.")
    parser.add_argument("--seed", type=int, default=42, help="Base seed.")
    parser.add_argument("--out", default=str(SERVER_ROOT / "reports" / "latest"), help="Output directory.")
    return parser.parse_args()


async def _main() -> int:
    args = _parse_args()
    modes = ["no_comm", "comm_no_memory", "full"] if args.mode == "all" else ["full"]
    seeds = [int(args.seed) + i for i in range(max(1, int(args.runs)))]

    all_runs: list[dict] = []
    for scenario in args.scenarios:
        for mode in modes:
            for seed in seeds:
                res = await run_scenario(scenario, seed=seed, mode=mode)
                all_runs.append(res)

    bundle = build_experiment_bundle(
        runs=all_runs,
        seeds=seeds,
        modes=modes,
        scenarios=list(args.scenarios),
    )
    paths = write_report_artifacts(bundle, args.out)
    print(f"Config hash: {bundle['metadata']['config_hash']}")
    print(f"Prompt version: {bundle['metadata']['prompt_version']}")
    print(f"Total runs: {bundle['metadata']['total_runs']}")
    for k, p in paths.items():
        print(f"Wrote {k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
