from __future__ import annotations

import csv
import json

from app.brain.context_builder import PROMPT_VERSION
from app.experiment.harness import load_scenario, run_scenario
from app.experiment.metrics import build_experiment_bundle, compute_config_hash
from app.experiment.report import write_report_artifacts


def test_phase8_scenario_pack_loads():
    expected = [
        "independent_intelligence",
        "broken_machine",
        "player_engineer_rumor",
        "behavioural_evolution",
        "memory_ablation",
    ]
    for name in expected:
        sc = load_scenario(name)
        assert sc.name == name
        assert sc.days >= 1
        assert sc.assertions


def test_config_hash_is_deterministic():
    cfg_a = {"prompt_version": PROMPT_VERSION, "seeds": [42, 43], "modes": ["full"]}
    cfg_b = {"modes": ["full"], "seeds": [42, 43], "prompt_version": PROMPT_VERSION}
    cfg_c = {"modes": ["no_comm"], "seeds": [42, 43], "prompt_version": PROMPT_VERSION}
    assert compute_config_hash(cfg_a) == compute_config_hash(cfg_b)
    assert compute_config_hash(cfg_a) != compute_config_hash(cfg_c)


async def test_phase8_report_generation_end_to_end(tmp_path):
    runs = []
    for mode in ("no_comm", "comm_no_memory", "full"):
        for seed in (42, 43):
            res = await run_scenario("broken_machine", days=2, seed=seed, mode=mode)
            runs.append(res)

    bundle = build_experiment_bundle(
        runs=runs,
        seeds=[42, 43],
        modes=["no_comm", "comm_no_memory", "full"],
        scenarios=["broken_machine"],
    )
    assert bundle["metadata"]["prompt_version"] == PROMPT_VERSION
    assert bundle["metadata"]["total_runs"] == 6
    assert bundle["summary"]["broken_machine:full"]["task_completion_rate"] == 1.0
    assert bundle["summary"]["broken_machine:full"]["info_transfer_rate"] == 1.0
    assert bundle["summary"]["broken_machine:no_comm"]["info_transfer_rate"] == 0.0

    paths = write_report_artifacts(bundle, tmp_path / "report")
    assert paths["metrics_json"].exists()
    assert paths["summary_csv"].exists()
    assert paths["report_md"].exists()

    loaded = json.loads(paths["metrics_json"].read_text(encoding="utf-8"))
    assert loaded["metadata"]["config_hash"] == bundle["metadata"]["config_hash"]

    with paths["summary_csv"].open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3

    md = paths["report_md"].read_text(encoding="utf-8")
    assert "Reproducibility Metadata" in md
    assert "Aggregate Results" in md
    assert "Limitations & Honest Notes" in md
