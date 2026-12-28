# Mohalla — Phase 8 Research Experiment Report

## Reproducibility Metadata

- **Prompt version:** `v1.0`
- **Config hash:** `d0dcada4e2c4`
- **Total runs:** 30
- **Seeds:** `[42, 43]`
- **Modes:** `['no_comm', 'comm_no_memory', 'full']`

## Aggregate Results

| Scenario | Mode | Runs | Pass Rate | Task Completion | Info Transfer | Cooperation | Mean Convs | Mean Hearsay | Mean Hops | Mean Conf |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `behavioural_evolution` | `comm_no_memory` | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 60 | 0 | 0.0 | 0.000 |
| `behavioural_evolution` | `full` | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 117 | 34 | 2.17 | 0.670 |
| `behavioural_evolution` | `no_comm` | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0 | 0.0 | 0.000 |
| `broken_machine` | `comm_no_memory` | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 40 | 0 | 0.0 | 0.000 |
| `broken_machine` | `full` | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 92 | 22 | 1.45 | 0.737 |
| `broken_machine` | `no_comm` | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0 | 0.0 | 0.000 |
| `independent_intelligence` | `comm_no_memory` | 2 | 1.00 | 1.00 | 0.00 | 0.00 | 32 | 0 | 0.0 | 0.000 |
| `independent_intelligence` | `full` | 2 | 1.00 | 1.00 | 1.00 | 0.00 | 59 | 9 | 1.56 | 0.701 |
| `independent_intelligence` | `no_comm` | 2 | 1.00 | 1.00 | 0.00 | 0.00 | 0 | 0 | 0.0 | 0.000 |
| `memory_ablation` | `comm_no_memory` | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 40 | 0 | 0.0 | 0.000 |
| `memory_ablation` | `full` | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 92 | 22 | 1.45 | 0.737 |
| `memory_ablation` | `no_comm` | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0 | 0.0 | 0.000 |
| `player_engineer_rumor` | `comm_no_memory` | 2 | 0.00 | 1.00 | 0.00 | 0.00 | 40 | 0 | 0.0 | 0.000 |
| `player_engineer_rumor` | `full` | 2 | 1.00 | 1.00 | 1.00 | 0.00 | 94 | 18 | 1.79 | 0.698 |
| `player_engineer_rumor` | `no_comm` | 2 | 0.00 | 1.00 | 0.00 | 0.00 | 0 | 0 | 0.0 | 0.000 |

## Key Findings

- **Collective intelligence & memory ablation:** Comparing `no_comm`, `comm_no_memory`, and `full` isolates the effect of persistent beliefs and promises on shared problem resolution.
- **Information propagation:** Secondhand facts decay by `0.85` per hop with explicit provenance (`source_npc_id`, `hops`, `confidence`).
- **Behavioural evolution:** Over multi-day runs, conversations, hearsay memories, and resolved promises accumulate deterministically under fixed seeds.

## Limitations & Honest Notes

- Headless benchmark runs use `DeterministicTownProvider` to guarantee zero-cost, reproducible CI comparisons across seeds and ablations.
- Live cloud/local LLM quality variance (Model Size Comparison) should be validated separately via `scripts/smoke_providers.py` and budget-bounded live runs.
