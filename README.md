# Mohalla Dialogue Backend (Experiment)

FastAPI + SQLite backend for **MINIVERSE / SmartNPC** player↔NPC dialogue. It stores NPC profiles, memories, relationships, conversations, and LLM call logs, and serves the `/api/dialogue/*` endpoints consumed by the Godot client.

- **Godot client:** [vrushabh-hirap/miniverse](https://github.com/vrushabh-hirap/miniverse)
- **Dialogue backend:** this repository (`Experiment`)
- **Related design notes:** `IMPLEMENTATION_PLAN.md` in this repository

> **Port note:** Mohalla listens on **`http://127.0.0.1:8001`** by default. The separate MINIVERSE voice backend (Kokoro TTS + Whisper STT) lives in the sibling `miniverse` repository and listens on **port `8000`**. They must not share a port, and the Godot `DialogueManager.mohalla_server_url` defaults to `8001`.

---

## Current Status (Phase 1)

- All six Amberbrook residents resolve to seeded Mohalla profiles, so every Godot NPC can start, hold, and end a dialogue session.
- The dialogue endpoint returns `reply`, `action_taken`, `speech`, `provider`, and `used_fallback`; the Godot client displays `action_taken` as a dialogue note.
- A single process-wide `LLMRouter` enforces provider ordering, rate limits (RPM/RPD/TPM/TPD), concurrency, cooldowns, cloud budgets, and request deadlines.
- `/api/health` verifies required database tables, schema readiness, seed presence, and seed completeness. A fresh/empty database returns a clear `503` from dialogue endpoints instead of a `500`.
- Memory recall, relationship updates, action validation, and LLM call logging are implemented and covered by tests.
- **Not yet implemented (Phase 2):** applying `action_taken` to physical NPC movement/world state in Godot and persistent object stock/inventory simulation.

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
- `POST /api/dialogue/message` — `{ "session_id": 1, "text": "Hello" }` → `{ reply, action_taken, speech, provider, used_fallback }`
- `POST /api/dialogue/end` — `{ "session_id": 1 }` → `{ ok: true }`
- `GET /api/health` — database/schema/seed readiness, simulation minute, websocket/queue status

The process-wide `LLMRouter` is shared across requests, so provider cooldowns, rate limits, and per-sim-day cloud budgets are not reset on every message. Provider failures fall back through the configured routing order and ultimately to a safe local fallback reply (still using a stable JSON response shape).

---

## Configuration

- `config/llm.yaml` — provider models, routing order, per-provider limits, and cloud budget.
- `config/simulation.yaml` — simulation and memory settings.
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
    │   ├── api/dialogue.py    # Dialogue endpoints
    │   ├── brain/             # Context building, prompt loop, parsing
    │   ├── llm/               # Shared router and provider adapters
    │   ├── memory/            # Memory storage, retrieval, importance
    │   ├── rules/             # Rules engine
    │   ├── actions/           # Action registry + validator
    │   ├── schemas/           # API/action schemas
    │   └── db/                # SQLite session, models, FTS, schema checks
    ├── seeds/                 # cast.json and places.yaml
    ├── scripts/
    │   ├── seed_db.py         # Idempotent schema + seed setup
    │   ├── chat_doctor.py     # CLI smoke chat helper
    │   └── smoke_providers.py # Provider connectivity smoke helper
    ├── tests/                 # Health, router, memory, validator, Phase 1 API tests
    └── data/                  # Generated SQLite DB (gitignored)
```

---

## Tests

Run from `Experiment/server`:

```bash
.venv/bin/pytest -q
```

The suite uses deterministic `FakeLLMProvider` instances and temporary SQLite databases; it does not consume live API quota or touch the real database.

---

## Troubleshooting

- **`/api/health` shows `degraded`, `/api/dialogue/start` returns `503`** — run `.venv/bin/python scripts/seed_db.py` from `server/`; missing tables or an unseeded database are reported in the health payload.
- **`Connection refused` from the Godot client** — start Mohalla with the uvicorn command above on port `8001`, and make sure the voice backend is using port `8000`, not `8001`.
- **All replies use fallback / provider errors** — check `.env` keys, `config/llm.yaml` routing, and provider rate limits/cooldowns. `/api/health` and server logs show the active state.
- **Godot shows an offline status** — start the server and confirm `curl http://127.0.0.1:8001/api/health` returns `"status":"ok"`; if it is unavailable, the Godot client deliberately falls back to local replies and shows the error.
