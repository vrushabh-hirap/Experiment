# Mohalla Dialogue Backend (Experiment)

FastAPI + SQLite backend for **MINIVERSE / SmartNPC** player↔NPC dialogue. It stores NPC profiles, memories, relationships, conversations, and LLM call logs, and serves the `/api/dialogue/*` endpoints consumed by the Godot client.

- **Godot client:** [vrushabh-hirap/miniverse](https://github.com/vrushabh-hirap/miniverse)
- **Dialogue backend:** this repository (`Experiment`)
- **Related design notes:** `IMPLEMENTATION_PLAN.md` in this repository

> **Port note:** Mohalla listens on **`http://127.0.0.1:8001`** by default. The separate MINIVERSE voice backend (Kokoro TTS + Whisper STT) lives in the sibling `miniverse` repository and listens on **port `8000`**. They must not share a port, and the Godot `DialogueManager.mohalla_server_url` defaults to `8001`.

---

## Current Status (Phase 4)

- **Phase 1 — dialogue & memory:** all six Amberbrook residents resolve to seeded profiles; dialogue replies include `action_taken`, `speech`, `provider`, `used_fallback`, and `learned_facts`; the shared `LLMRouter` enforces routing, limits, budgets, and deadlines; `/api/health` checks tables, schema, and seeds.
- **Phase 2 — server-authoritative world:** SQLite world state, places, world objects (stock/affordances), inventory, action validation/execution, movement, `say`, repair/restock, WebSocket broadcasts (`snapshot`, `npc_action`, `npc_said`, `object_state`), and the Godot client sync all six residents from the server.
- **Phase 3 — schedules & autonomy:** per-NPC daily schedules, needs, daily planning, background think chain, offline catch-up, and a retired schedule/needs engineer (`leo`) with a workshop bench.
- **Phase 4 — two NPCs, communication, knowledge & rumors:**
  - **KnowledgeService** (`knowledge` table + facts registry): observation writes, hearsay transfers with confidence decay (`0.85`/hop), hop limits, minimum confidence, source provenance, and prompt injection of active beliefs.
  - **NPC↔NPC conversations:** proximity/social/cooldown meeting trigger, deterministic Tier 0 exchanges plus whole-exchange LLM prompt (`npc_npc` route), transcript validation that rejects invented or unverified facts, relationship deltas, social-need relief, and `npc_conversation` WS broadcasts.
  - **Perception:** `say` events write hearsay memories/knowledge for nearby listeners (only facts the speaker actually knows) and queue listener thinks.
  - **Promises:** creation during conversations, due times, fulfillment checks against world events/state, and broken-promise trust/respect penalties, mood changes, and memories.
  - **Shared problem scenario:** `hospital_supply_machine` can break (`object_broken`) and be repaired by Leo with a wrench and engineer skill, holding a 30 sim-minute reservation. The doctor discovers/tells Leo, Leo promises, repairs, and knowledge updates.
  - **Ablations & harness:** `scenarios/*.yaml` + `scripts/simulate.py` run deterministic 2-day scenarios (`full`, `no_comm`, `comm_no_memory`) and emit JSON metrics/assertions.
  - **Godot integration:** `mohalla_client.gd` handles `npc_conversation` transcripts as speech bubbles and HUD notifications; `dialogue_manager.gd` surfaces `learned_facts` as memory notes.

---

## Quick Start

Clone both repositories side by side so the Godot client can find this folder as `../Experiment`:

```bash
git clone https://github.com/vrushabh-hirap/miniverse.git
git clone https://github.com/vrushabh-hirap/Experiment.git
cd Experiment/server
```

Then run these commands from `Experiment/server`:

```bash
# 1. Create a virtual environment and install dependencies (first time only)
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 2. Configure API keys (first time only; .env is gitignored)
cp ../.env.example ../.env
$EDITOR ../.env
chmod 600 ../.env

# 3. Initialize schema + seed the cast (idempotent; safe to rerun)
.venv/bin/python scripts/seed_db.py

# 4. Start the dialogue server on port 8001
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8001
```

The SQLite database is created at `server/data/mohalla.db` and is gitignored. `scripts/seed_db.py` is idempotent and preserves existing conversations.

Verify it is ready:

```bash
curl -s http://127.0.0.1:8001/api/health
# {"status":"ok","env":"development","db":{"ok":true,"journal_mode":"wal","schema_ready":true},
#  "seeded":true,"npcs":6,"sim_min":540,"ws_clients":0,"queue_len":0}
```

If the database is missing or empty, `/api/health` reports `"status":"degraded"` with `missing_tables`/`seeded:false`, and `/api/dialogue/start` returns `503` instead of `500`. Run `scripts/seed_db.py` to fix it. Interactive API docs are available at `http://127.0.0.1:8001/docs` while the server is running.

---

## Seeded Cast

Dr. Nora (`doctor_01`) is the full Phase 1 doctor profile. The other five Amberbrook residents shown in the Godot town are seeded with lightweight profiles so every frontend NPC can hold a dialogue:

| Frontend id | Backend id | Name | Role |
|---|---|---|---|
| `nora` | `doctor_01` | Dr. Nora | Town Doctor |
| `maya` | `maya` | Maya | Café Barista |
| `leo` | `leo` | Leo | Engineer |
| `eli` | `eli` | Eli | Market Vendor |
| `iris` | `iris` | Iris | Gardener |
| `sam` | `sam` | Sam | Resident |

NPC lookup accepts exact ids, exact names, unambiguous name tokens (`nora` → `Dr. Nora`), or an unambiguous profession (`doctor`). Stray substrings such as `a` and unknown NPCs are rejected. Whitespace-only messages are also rejected with `4xx` responses.

Seed data lives in `server/seeds/cast.json` (resident profiles and memories) and `server/seeds/places.yaml` (town places and objects).

---

## API

- `POST /api/dialogue/start` — `{ "npc_id": "nora" }` → `{ session_id, npc_id, npc_name }`
- `POST /api/dialogue/message` — `{ "session_id": 1, "text": "Hello" }` → `{ reply, action_taken, speech, provider, used_fallback, learned_facts }`
- `POST /api/dialogue/end` — `{ "session_id": 1 }` → `{ ok: true }`
- `GET /api/health` — database/schema/seed readiness, simulation minute, websocket/queue status
- `GET /api/world/snapshot` — clock, places, objects, NPC states
- `GET /api/npcs/{npc_id}` — profile, state, relationships, recent memories, `knowledge`, and `promises`
- `GET /api/npcs/{npc_id}/memories?q=...` — memory search
- `GET /api/npcs/{npc_id}/prompt-preview` — rendered decision prompt with beliefs and promises
- `POST /api/events/inject` — inject world events (for example `object_broken` on `hospital_supply_machine`)
- `WS /ws/world` — `snapshot`, `clock`, `npc_action`, `npc_said`, `npc_conversation`, `object_state`, `event`

The process-wide `LLMRouter` is shared across requests, so provider cooldowns, rate limits, and per-sim-day cloud budgets are not reset on every message. Provider failures fall back through the configured routing order and ultimately to a safe local fallback reply (still using a stable JSON response shape). Player messages that state canonical facts (such as “I am an engineer”) are recorded as `source_type="player"` beliefs and can spread secondhand through rumors; if an NPC greets the player while knowing one, the reply acknowledges it.

---

## Configuration

- `config/llm.yaml` — provider models, routing order, per-provider limits, and cloud budget.
- `config/simulation.yaml` — simulation, memory, and Phase 4 `communication` settings (`enabled`, `persistent_memory`, `use_llm`, `llm_for_small_talk`, cooldowns, decay, hop limits).
- `../.env` — API keys and optional overrides. Copy from `.env.example`:
  - `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`
  - optional `OPENROUTER_FREE_MODEL`
  - optional `MOHALLA_DB_PATH`, `MOHALLA_ENV`

Never commit `.env`; keep its permissions at `600`. At least one configured cloud provider key is needed for live LLM replies; tests and local fallback do not consume API quota.

---

## Project Layout

```text
Experiment/
├── README.md                  # This guide
├── IMPLEMENTATION_PLAN.md     # Phase plan and architecture notes
├── .env.example               # Environment template (never commit .env)
├── config/
│   ├── llm.yaml               # Providers, routing, limits, budgets
│   └── simulation.yaml        # Simulation/memory settings
└── server/
    ├── pyproject.toml         # Dependencies + pytest config
    ├── app/
    │   ├── main.py            # FastAPI app and route wiring
    │   ├── api/               # Dialogue, world, admin, WS endpoints
    │   ├── brain/             # Context building, prompt loop, triggers, scheduler
    │   ├── communication/     # CommConfig, meeting/conversation engine, say perception
    │   ├── knowledge/         # Facts registry, KnowledgeService, PromiseService
    │   ├── experiment/        # Headless scenario harness + deterministic provider
    │   ├── sim/               # SimEngine, clock, runtime loop, needs
    │   ├── actions/           # Action registry, validator, executor
    │   ├── llm/               # Shared router and provider adapters
    │   ├── memory/            # Memory storage, retrieval, importance
    │   ├── rules/             # Rules engine (needs, mood, relationships)
    │   ├── schemas/           # API/action/conversation schemas
    │   └── db/                # SQLite session, models, FTS, migrations, schema checks
    ├── scenarios/             # Phase 4 YAML scenarios + assertions
    ├── seeds/                 # cast.json, places.yaml, schedules.yaml, knowledge.yaml
    ├── scripts/
    │   ├── seed_db.py         # Idempotent schema + seed setup
    │   ├── simulate.py        # Headless Phase 4 experiment runner
    │   ├── chat_doctor.py     # CLI smoke chat helper
    │   └── smoke_providers.py # Provider connectivity smoke helper
    ├── tests/                 # Phase 1-4 deterministic tests
    └── data/                  # Generated SQLite DB (gitignored)
```

---

## Phase 4 Experiment Harness

Run headless deterministic scenarios from `Experiment/server`:

```bash
# Single seeded broken-machine run (2 sim days)
.venv/bin/python scripts/simulate.py --scenario broken_machine --days 2 --seed 42

# Compare no communication / communication without persistent memory / full
.venv/bin/python scripts/simulate.py --scenario broken_machine --days 2 --seed 42 --mode all --runs 10

# Player tells Maya "I am an engineer"; by Day 2 Leo knows it secondhand and greets accordingly
.venv/bin/python scripts/simulate.py --scenario player_engineer_rumor --days 2 --seed 42
```

The harness runs a deterministic prompt-inspecting fake provider so outcomes come from the normal brain/action/communication flow rather than hard-coded workflow code. Each run returns JSON metrics (conversations, promises, knowledge transfers, machine state, assertion results). The exit tests verify 10 seeded runs with information transfer in knowledge + memories and a measurably higher broken-machine resolution rate with communication + persistent memory than with either ablation.

---

## Tests

Run from `Experiment/server`:

```bash
.venv/bin/pytest -q
```

The suite uses deterministic `FakeLLMProvider` instances and temporary SQLite databases; it does not consume live API quota or touch the real database. Phase 4 coverage includes `tests/test_phase4_knowledge.py` (beliefs, hearsay decay/hops, transcript validation, meeting/cooldowns, `say` perception, repair rules, promise lifecycle, player-fact rumors) and `tests/test_phase4_exit.py` (10 seeded broken-machine runs + ablations, player-engineer rumor reaches Leo secondhand and changes his greeting).

---

## Troubleshooting

- **`/api/health` shows `degraded`, `/api/dialogue/start` returns `503`** — run `.venv/bin/python scripts/seed_db.py` from `server/`; missing tables or an unseeded database are reported in the health payload.
- **`Connection refused` from the Godot client** — start Mohalla with the uvicorn command above on port `8001`, and make sure the voice backend is using port `8000`, not `8001`.
- **All replies use fallback / provider errors** — check `.env` keys, `config/llm.yaml` routing, and provider rate limits/cooldowns. `/api/health` and server logs show the active state.
- **Godot shows an offline status** — start the server and confirm `curl http://127.0.0.1:8001/api/health` returns `"status":"ok"`; if it is unavailable, the Godot client deliberately falls back to local replies and shows the error.
