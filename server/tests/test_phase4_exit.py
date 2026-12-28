from __future__ import annotations

import pytest

from app.experiment.harness import MODE_SETTINGS, load_scenario, run_scenario


def test_phase4_scenarios_load_with_assertions():
    broken = load_scenario("broken_machine")
    assert broken.days == 2
    assert any(e.get("type") == "object_broken" for e in broken.inject_events)
    assert any(a.get("type") == "knowledge_hearsay" for a in broken.assertions)
    rumor = load_scenario("player_engineer_rumor")
    assert any(a.get("type") == "greeting" for a in rumor.assertions)
    assert set(MODE_SETTINGS) == {"no_comm", "comm_no_memory", "full"}


async def test_phase4_exit_broken_machine_10_seeded_runs_and_ablations(tmp_path):
    """Exit test: info transfer in 10/10 seeded runs and higher resolution than ablations."""
    full_runs = []
    for seed in range(42, 52):
        result = await run_scenario(
            "broken_machine",
            days=2,
            seed=seed,
            mode="full",
            db_path=tmp_path / f"full_{seed}.db",
        )
        full_runs.append(result)
        assert result["passed"], result["assertion_results"]
        assert result["machine_working"] is True
        assert result["promises_fulfilled"] >= 1
        # Info passed from one NPC to the engineer, verified in knowledge + memories.
        leo_transfer = [
            t
            for t in result["knowledge_transfers"]
            if t["npc_id"] == "leo"
            and t["fact_key"] == "machine:hospital_supply_machine:broken"
            and t["source_type"] == "hearsay"
            and t["hops"] >= 1
        ]
        assert leo_transfer, result["knowledge_transfers"]
        assert result["hearsay_memories"] >= 1

    full_rate = sum(1 for r in full_runs if r["machine_working"]) / len(full_runs)
    assert full_rate == 1.0

    ablation_rates = {}
    for mode in ("no_comm", "comm_no_memory"):
        runs = []
        for seed in (42, 43, 44):
            result = await run_scenario(
                "broken_machine",
                days=2,
                seed=seed,
                mode=mode,
                db_path=tmp_path / f"{mode}_{seed}.db",
            )
            runs.append(result)
            # Without persistent knowledge the engineer cannot learn or resolve it.
            assert not any(
                t["npc_id"] == "leo"
                and t["fact_key"] == "machine:hospital_supply_machine:broken"
                for t in result["knowledge_transfers"]
            )
            assert result["promises_created"] == 0
        ablation_rates[mode] = sum(1 for r in runs if r["machine_working"]) / len(runs)
    assert ablation_rates["no_comm"] == 0.0
    assert ablation_rates["comm_no_memory"] == 0.0
    assert full_rate > ablation_rates["no_comm"]
    assert full_rate > ablation_rates["comm_no_memory"]

    # Communication-without-memory still creates meetings; no persistent facts do.
    sample = await run_scenario(
        "broken_machine",
        days=1,
        seed=42,
        mode="comm_no_memory",
        db_path=tmp_path / "comm_no_memory_sample.db",
    )
    assert sample["conversations"] > 0
    assert sample["knowledge_transfers"] == []


async def test_phase4_exit_player_engineer_rumor_reaches_engineer_secondhand(tmp_path):
    result = await run_scenario(
        "player_engineer_rumor",
        days=2,
        seed=42,
        mode="full",
        db_path=tmp_path / "rumor_full.db",
    )
    assert result["passed"], result["assertion_results"]
    leo_transfer = [
        t
        for t in result["knowledge_transfers"]
        if t["npc_id"] == "leo" and t["fact_key"] == "player:is_engineer"
    ]
    assert leo_transfer
    assert leo_transfer[0]["source_type"] == "hearsay"
    assert leo_transfer[0]["source_npc_id"] not in (None, "player")
    assert leo_transfer[0]["hops"] >= 1
    leo_replies = [
        r for r in result["player_replies"] if r["npc_id"] == "leo"
    ]
    assert leo_replies and "engineer" in leo_replies[-1]["reply"].lower()

    no_comm = await run_scenario(
        "player_engineer_rumor",
        days=2,
        seed=42,
        mode="no_comm",
        db_path=tmp_path / "rumor_no_comm.db",
    )
    assert no_comm["passed"] is False
    assert not any(
        t["npc_id"] == "leo" and t["fact_key"] == "player:is_engineer"
        for t in no_comm["knowledge_transfers"]
    )
    no_mem = await run_scenario(
        "player_engineer_rumor",
        days=2,
        seed=42,
        mode="comm_no_memory",
        db_path=tmp_path / "rumor_no_mem.db",
    )
    assert no_mem["passed"] is False
    assert no_mem["knowledge_transfers"] == []
