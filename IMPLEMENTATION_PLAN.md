# Mohalla — Complete Backend Implementation Plan

> Companion to `Mohalla_Project_Plan.pdf`. This document turns the plan into a concrete,
> buildable engineering roadmap: architecture, database, API contracts, NPC brain internals,
> LLM router, simulation engine, and a phase-by-phase execution checklist with exit tests.

---

## 0. Ground Rules (never break these)

1. **The server owns the truth.** Positions, inventories, health, relationships, time — all live in the Python server + SQLite. Godot only renders and sends intents.
2. **The LLM only proposes.** It returns a JSON *action proposal*. The server validates and executes it. The LLM never edits state directly.
3. **The model has no memory.** Every call is built fresh from DB data (identity, situation, retrieved memories). Memory lives in SQLite.
4. **Deterministic stays deterministic.** Pathfinding, schedules, needs decay, inventory math, validation, quota accounting — pure Python rules, never LLM.
5. **Build one NPC first.** One reliable doctor > ten unreliable NPCs. Every phase has an exit test; do not move on until it passes.
6. **Everything is logged and reproducible.** Events + LLM call audit + fixed seeds per run.

### Recommended stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.12 | FastAPI + asyncio ecosystem, easy provider SDKs |
| Web server | FastAPI + Uvicorn | REST + WebSocket in one process |
| Database | SQLite (WAL mode) via SQLAlchemy 2 + Alembic | Zero-ops, file backup, migrate to Postgres later |
| Search in memory | SQLite **FTS5** for keyword candidates + Python scoring | No vector DB needed in v1 |
| HTTP client | `httpx` (async) | All LLM providers are HTTP/OpenAI-compatible |
| Local LLM | Ollama (`qwen2.5:1.5b-instruct`, later 3B) | Tier-1 fallback and cheap sub-tasks |
| Cloud LLM | Groq, Cerebras, OpenRouter, Gemini (config-driven) | Free tiers behind our router |
| Game client | Godot 4 (separate folder) | Per project plan |
| Tests | pytest + pytest-asyncio + **FakeLLM provider** | Deterministic tests without burning quota |
| Config | YAML (`config/*.yaml`) + `.env` for secrets | No hard-coded providers/models |

> **Decision on n8n:** keep the NPC Brain as a **plain Python module behind an HTTP contract**
> (`POST /brain/decide` → JSON decision). Why: unit-testable with fake LLMs, no extra network hop
> or concurrency limits, no JSON-mangling nodes, easy prompt versioning. A thin `N8nBrainBackend`
> adapter can forward the same contract to an n8n webhook later for visual inspection. The
> architecture from the PDF is preserved (one brain, ten data profiles, same interface).
> If you want to use n8n from day one, implement the same contract as a workflow — nothing else changes.

---

## 1. Repository Layout

```
mohalla/
├─ server/
│  ├─ app/
│  │  ├─ main.py                 # FastAPI app factory, lifespan (start/stop sim engine)
│  │  ├─ config.py               # settings: env + yaml loaders
│  │  ├─ api/
│  │  │  ├─ world.py             # snapshot, npc inspect, admin controls
│  │  │  ├─ ws.py                # /ws/world realtime hub
│  │  │  ├─ dialogue.py          # player ↔ NPC talk endpoints
│  │  │  └─ admin.py             # sim speed, advance, inject event, metrics
│  │  ├─ db/
│  │  │  ├─ models.py            # SQLAlchemy models
│  │  │  ├─ session.py           # engine, WAL pragmas, session factory, write lock
│  │  │  └─ migrations/          # Alembic
│  │  ├─ schemas/                # Pydantic v2 request/response/action models
│  │  ├─ world/
│  │  │  ├─ map.py               # tilemap grid, A* pathfinding
│  │  │  ├─ state.py             # WorldState facade (read/write, transactions)
│  │  │  └─ events.py            # event journal + in-process event bus
│  │  ├─ actions/
│  │  │  ├─ registry.py          # action catalog + allowed-action filter
│  │  │  ├─ validator.py         # preconditions, target resolution
│  │  │  └─ handlers/            # move_to.py, talk_to.py, say.py, use_object.py, ...
│  │  ├─ brain/
│  │  │  ├─ loop.py              # perceive→retrieve→prompt→llm→validate→execute→observe→remember
│  │  │  ├─ context_builder.py   # prompt blocks + token budgeting
│  │  │  ├─ scheduler.py         # priority queue + worker pool
│  │  │  ├─ triggers.py          # what wakes an NPC (and whether LLM is needed)
│  │  │  ├─ parsers.py           # JSON repair/parse, schema validation, retries
│  │  │  └─ prompts/             # versioned prompt templates (.j2 / .txt)
│  │  ├─ memory/
│  │  │  ├─ store.py             # write memories
│  │  │  ├─ retrieval.py         # scoring + FTS candidate generation
│  │  │  ├─ importance.py        # rule-based importance table
│  │  │  └─ consolidation.py     # nightly summarisation
│  │  ├─ knowledge/
│  │  │  ├─ facts.py             # canonical facts, beliefs, hearsay, propagation
│  │  │  └─ conversations.py     # NPC↔NPC conversation generator + applier
│  │  ├─ rules/
│  │  │  ├─ needs.py             # decay/restore, thresholds
│  │  │  ├─ mood.py              # mood shifts + decay to baseline
│  │  │  ├─ relationships.py     # trust/affection/respect deltas + caps
│  │  │  └─ personality.py       # bounded ±0.02 rule changes + audit log
│  │  ├─ llm/
│  │  │  ├─ router.py            # tier selection, failover, budget guard
│  │  │  ├─ providers/           # groq.py, cerebras.py, openrouter.py, gemini.py, ollama.py, fake.py
│  │  │  ├─ quota.py             # persisted RPM/TPM/RPD/TPD tracking + reset windows
│  │  │  └─ json_mode.py         # provider-native schema/JSON helpers
│  │  ├─ sim/
│  │  │  ├─ clock.py             # sim minutes, speed, pause, wall-clock anchor
│  │  │  ├─ engine.py            # tick loop, event-based advance, time-jump
│  │  │  └─ schedules.py         # daily schedule evaluation
│  │  ├─ experiments/
│  │  │  ├─ scenarios.py         # scenario loader (YAML), setup + assertions
│  │  │  ├─ runner.py            # headless multi-day runs, seeds
│  │  │  └─ metrics.py           # metric calculators
│  │  └─ observability/          # structured logging, trace ids, dashboard routes
│  ├─ seeds/                     # cast.json, places.yaml, objects.yaml, schedules.yaml, scenarios/
│  ├─ scripts/                   # smoke_providers.py, seed_db.py, simulate.py
│  ├─ tests/
│  └─ pyproject.toml
├─ config/
│  ├─ llm.yaml                   # providers, limits, routing table, budgets
│  └─ simulation.yaml            # speed, needs rates, memory weights, caps
├─ client/                       # Godot 4 project (separate)
├─ docs/                         # this plan, API docs, experiment reports
└─ .env.example
```

---

## 2. Runtime Architecture (inside one FastAPI process)

```
┌────────────────────────────── FastAPI ──────────────────────────────┐
│  REST + WS API  ◄──────►  WorldService (state, transactions)         │
│                                │                                     │
│  SimEngine (tick loop) ──► Schedules, Needs, EventBus                │
│        │                         │                                   │
│        └──► ThinkScheduler (priority queue + N workers)              │
│                   │                                                  │
│                   ▼                                                  │
│              NPCBrain.loop()                                         │
│   perceive → retrieve → prompt → LLMRouter → parse/validate          │
│   → execute (WorldService) → observe → remember (Memory/Knowledge)   │
│                                                                      │
│  MemoryService (FTS5 + scoring)   KnowledgeService (facts, gossip)   │
│  RuleEngine (needs/mood/relations/personality)                       │
│  LLMRouter → Tier0 rules | Tier1 Ollama | Tier2 Groq/Cerebras/...    │
│                                                                      │
│  SQLite (WAL): single writer via asyncio lock; transactions for      │
│  reservations and multi-row updates                                  │
└──────────────────────────────────────────────────────────────────────┘
```

**In-process background tasks (started in FastAPI `lifespan`):**
- `SimEngine.run()` — advances sim clock, processes timers/schedules/needs.
- `ThinkScheduler.run()` — pulls think requests by priority, runs NPCBrain with bounded concurrency.
- `Consolidator.run()` — nightly memory summarisation + mood/relationship decay.
- `QuotaResetTask` — resets daily provider counters at provider reset time.

**Why one process:** SQLite is single-writer; asyncio avoids thread contention; LLM calls are I/O-bound; restarts are trivial. Scale path later: Postgres + separate worker process, no API changes.

---

## 3. Database Schema (SQLite, v1)

All timestamps in **sim minutes** (`sim_min`, integer, minutes since sim epoch) plus an ISO text
form for display. Human wall time only in audit tables (`llm_calls.created_at`, etc.).

### 3.1 World & NPCs

```sql
CREATE TABLE places (
  id TEXT PRIMARY KEY,            -- 'hospital', 'clinic_room_2', 'workshop', 'shop'
  name TEXT NOT NULL,
  type TEXT,                      -- building|room|outdoor
  parent_id TEXT REFERENCES places(id),
  rect_json TEXT,                 -- tile bounds [x,y,w,h]
  properties_json TEXT            -- e.g. {"open_hours":[420,1140]}
);

CREATE TABLE npcs (               -- static identity + personality (rarely changes)
  id TEXT PRIMARY KEY,            -- 'doctor_01'
  name TEXT NOT NULL,
  profession TEXT NOT NULL,
  age INTEGER,
  background TEXT,
  traits_json TEXT NOT NULL,      -- {"empathy":0.9,"patience":0.75,"sociability":0.6,"curiosity":0.5,"risk_taking":0.2,"stubbornness":0.4}
  values_json TEXT NOT NULL,      -- array of strings
  fears_json TEXT NOT NULL,
  speech_style TEXT,
  long_term_goals_json TEXT NOT NULL,
  home_place_id TEXT REFERENCES places(id),
  work_place_id TEXT REFERENCES places(id),
  baseline_mood TEXT DEFAULT 'neutral',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE npc_state (          -- live, mutable state
  npc_id TEXT PRIMARY KEY REFERENCES npcs(id) ON DELETE CASCADE,
  place_id TEXT REFERENCES places(id),
  tile_x INTEGER, tile_y INTEGER,
  facing TEXT DEFAULT 'south',
  activity TEXT DEFAULT 'idle',   -- idle|walking|working|eating|talking|sleeping
  current_action_json TEXT,       -- active ActionPlan (path, remaining duration...)
  current_intent TEXT,            -- last decision's next_intent (short-term working memory)
  current_goal TEXT,
  mood TEXT DEFAULT 'neutral',
  mood_intensity REAL DEFAULT 0.5,
  needs_json TEXT NOT NULL,       -- {"energy":0.8,"hunger":0.3,"social":0.6,"money":120}
  inventory_json TEXT NOT NULL,   -- {"fever_medicine":1,"wrench":1}
  is_sleeping INTEGER DEFAULT 0,
  updated_sim_min INTEGER,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE world_objects (
  id TEXT PRIMARY KEY,            -- 'hospital_supply_machine'
  name TEXT NOT NULL,
  type TEXT,                      -- machine|cabinet|door|money|crop|vehicle
  place_id TEXT REFERENCES places(id),
  tile_x INTEGER, tile_y INTEGER,
  state_json TEXT NOT NULL,       -- {"working":true,"stock":5} — arbitrary per type
  owner_npc_id TEXT,
  reserved_by TEXT,               -- NPC/player holding reservation (atomic claim)
  reserved_until_sim_min INTEGER,
  affordances_json TEXT           -- [{"verb":"inspect"},{"verb":"use"},{"verb":"repair","requires_item":"wrench","skill":"engineer","duration_min":30}]
);
CREATE INDEX idx_objects_place ON world_objects(place_id);

CREATE TABLE schedules (
  id INTEGER PRIMARY KEY,
  npc_id TEXT NOT NULL REFERENCES npcs(id) ON DELETE CASCADE,
  day_type TEXT DEFAULT 'all',    -- all|weekday|weekend
  start_min INTEGER NOT NULL,     -- minutes since midnight 0..1439
  end_min INTEGER NOT NULL,
  activity TEXT NOT NULL,         -- sleep|work|eat|socialise|patrol|free
  place_id TEXT REFERENCES places(id),
  priority INTEGER DEFAULT 5
);

CREATE TABLE promises (
  id INTEGER PRIMARY KEY,
  from_npc_id TEXT NOT NULL,
  to_npc_id TEXT NOT NULL,        -- may be 'player'
  description TEXT NOT NULL,
  status TEXT DEFAULT 'open' CHECK (status IN ('open','fulfilled','broken','cancelled')),
  created_sim_min INTEGER NOT NULL,
  due_sim_min INTEGER,
  resolved_sim_min INTEGER,
  source_event_id INTEGER
);
```

### 3.2 Memory, knowledge, relationships

```sql
CREATE TABLE memories (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  npc_id TEXT NOT NULL REFERENCES npcs(id) ON DELETE CASCADE,
  type TEXT NOT NULL CHECK (type IN ('episodic','semantic','social','summary','hearsay')),
  sim_min INTEGER NOT NULL,
  sim_time_text TEXT NOT NULL,    -- 'Day 4, 14:30'
  people_json TEXT DEFAULT '[]',  -- ['engineer_01','player']
  location_id TEXT,
  text TEXT NOT NULL,
  importance REAL NOT NULL,       -- 0..1
  emotion TEXT,                   -- grateful|worried|angry|neutral...
  source_type TEXT DEFAULT 'direct' CHECK (source_type IN ('direct','hearsay','summary','observation')),
  source_npc_id TEXT,             -- if hearsay: who told them
  source_memory_ids_json TEXT,    -- if summary: originals (never deleted)
  confidence REAL DEFAULT 1.0,
  last_accessed_sim_min INTEGER,
  access_count INTEGER DEFAULT 0,
  event_id INTEGER,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_mem_npc_time ON memories(npc_id, sim_min DESC);
CREATE INDEX idx_mem_npc_people ON memories(npc_id);

-- Keyword search over memory text (candidate generation before scoring)
CREATE VIRTUAL TABLE memories_fts USING fts5(
  text, people, content='memories', content_rowid='id'
);
-- triggers to keep FTS in sync on insert/update/delete

CREATE TABLE relationships (
  npc_id TEXT NOT NULL,
  other_id TEXT NOT NULL,         -- NPC id or 'player'
  trust REAL DEFAULT 0.5,         -- 0..1
  affection REAL DEFAULT 0.5,
  respect REAL DEFAULT 0.5,
  familiarity REAL DEFAULT 0.0,
  notes TEXT,
  updated_sim_min INTEGER,
  PRIMARY KEY (npc_id, other_id)
);

CREATE TABLE knowledge (          -- factual beliefs; enables propagation & rumors
  npc_id TEXT NOT NULL,
  fact_key TEXT NOT NULL,         -- 'player.profession' | 'hospital_supply_machine.status'
  value_json TEXT NOT NULL,       -- '"engineer"' | '"broken"'
  confidence REAL NOT NULL,       -- 1.0 direct; *0.85 per hop
  source TEXT NOT NULL,           -- 'observation'|'told'|'inferred'
  source_npc_id TEXT,
  hops INTEGER DEFAULT 0,
  is_true INTEGER DEFAULT 1,      -- for misinformation experiments
  learned_sim_min INTEGER NOT NULL,
  last_reinforced_sim_min INTEGER,
  PRIMARY KEY (npc_id, fact_key)
);
```

### 3.3 Events, conversations, audit, experiments

```sql
CREATE TABLE events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT,
  sim_min INTEGER NOT NULL,
  sim_time_text TEXT NOT NULL,
  type TEXT NOT NULL,             -- action_started|action_finished|action_failed|speech|conversation|
                                  -- object_broken|object_repaired|item_transferred|fact_learned|
                                  -- promise_made|promise_broken|mood_changed|personality_changed|problem_injected
  actors_json TEXT DEFAULT '[]',
  place_id TEXT,
  description TEXT,
  payload_json TEXT,
  result TEXT,                    -- success|failure|...
  importance REAL,
  caused_by_event_id INTEGER,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_events_time ON events(run_id, sim_min);

CREATE TABLE conversations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,             -- player_npc|npc_npc
  participants_json TEXT NOT NULL,
  place_id TEXT,
  started_sim_min INTEGER,
  ended_sim_min INTEGER,
  topic TEXT,
  transcript_json TEXT,           -- [{speaker, text, sim_min}]
  summary TEXT,
  outcome_json TEXT               -- {facts_shared:[...], promise_id:null, relationship_deltas:{...}}
);

CREATE TABLE llm_calls (          -- every attempt, including failures & retries
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT,
  request_id TEXT,
  npc_id TEXT,
  purpose TEXT,                   -- dialogue|decision|planning|npc_npc|importance|classify|summarise
  tier INTEGER,                   -- 0,1,2
  provider TEXT,
  model TEXT,
  prompt_tokens INTEGER,
  completion_tokens INTEGER,
  latency_ms INTEGER,
  success INTEGER,
  parse_ok INTEGER,
  schema_ok INTEGER,
  error TEXT,
  attempt INTEGER DEFAULT 1,
  sim_min INTEGER,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE provider_usage (     -- persisted quota ledger
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  usage_date TEXT NOT NULL,       -- provider-local date or UTC day
  requests INTEGER DEFAULT 0,
  tokens_in INTEGER DEFAULT 0,
  tokens_out INTEGER DEFAULT 0,
  window_json TEXT,               -- recent timestamps for RPM/TPM sliding window
  cooldown_until TEXT,            -- set on 429
  PRIMARY KEY (provider, model, usage_date)
);

CREATE TABLE runs (               -- simulation / experiment runs
  run_id TEXT PRIMARY KEY,
  name TEXT,
  seed INTEGER NOT NULL,
  scenario_id TEXT,
  config_json TEXT,
  status TEXT DEFAULT 'running',  -- running|paused|finished|failed
  sim_min_start INTEGER,
  sim_min_end INTEGER,
  started_at TEXT,
  ended_at TEXT,
  metrics_json TEXT
);

CREATE TABLE sim_meta (key TEXT PRIMARY KEY, value TEXT);
-- keys: sim_min, sim_speed (sim_min per real sec), paused, last_wall_time, active_run_id, world_version
```

**SQLite pragmas:** `journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout=5000`, `synchronous=NORMAL`.
**Write discipline:** one `asyncio.Lock` around multi-step write transactions in-process;
`BEGIN IMMEDIATE` for reservations (shared objects, inventory transfers).
**Migrations:** Alembic from day one; never edit schema by hand in a running DB.

---

## 4. Action System (the LLM ↔ world contract)

### 4.1 Action catalog

| Action | Params | Validator preconditions | Executor effect |
|---|---|---|---|
| `move_to` | `target` (place / npc / object / player) | target resolvable; reachable path exists | A* path; sets `activity=walking`; arrives after `dist/speed` sim-min; completes with observation |
| `talk_to` | `target`, optional `message` | target NPC/player exists, nearby (within radius) or walkable | Creates conversation (player: routes into dialogue endpoint; NPC: runs NPC↔NPC generator) |
| `say` | `message` | non-empty, length cap (e.g. 200 chars) | Emits speech event; nearby NPCs can *hear* (knowledge/memory hook); client TTS |
| `look_at` | `target` | exists | Sets facing; optional observation of visible state |
| `gesture` | `gesture` in `[wave, point, nod]` | — | Animation event |
| `use_object` | `object`, `use` (verb from affordances) | object in place/nearby; verb in affordances; required item present; not reserved | e.g. open cabinet, repair machine (duration), order supplies; may mutate `state_json` |
| `pick_up` | `item` or `object` id | item exists in object/place stock OR inventory of giver | Transactional inventory transfer |
| `give` | `item`, `target` | item in inventory; target nearby; target has capacity | Transactional transfer + memory + relationship delta |
| `inspect` | `object` or `target` | visible/nearby | Returns ground-truth state as observation (no state change) |
| `wait` | `duration_min` or `until_event` | duration within bounds | Sets wake timer; NPC idles/sleeps |
| `update_goal` | `goal` (short string) | length cap; allowed goals list or free text | Updates `current_goal`; logs event |

Extensible: new actions are registered in `actions/registry.py` + a handler module + validator rules.

### 4.2 Decision JSON (what the LLM returns)

```json
{
  "action": "move_to",
  "target": "engineer_01",
  "message": null,
  "item": null,
  "use": null,
  "duration_min": null,
  "goal": null,
  "reason": "Hospital supply machine is broken; engineer can help.",
  "next_intent": "ask engineer to inspect the machine"
}
```

- **Output schema is generated from the allowed-actions list** for this specific call (context filtering), so the model cannot pick an action whose preconditions clearly don't apply.
- Required: `action`, `reason`. `next_intent` optional but encouraged.
- Provider-native JSON/structured-output mode when supported; otherwise strict prompt + parser.

### 4.3 Validation pipeline

```
raw text → extract JSON (strip fences) → Pydantic parse
   │ fail → retry once with "Your previous reply was invalid: <error>. Return JSON only."
   │ fail → escalate to next-tier model once
   │ fail → safe default {"action":"wait","duration_min":5,"reason":"could not decide"}
→ semantic validation:
   1. action in allowed set
   2. target alias resolution (id, display name, "the doctor", "the player") → canonical id
   3. preconditions per handler (inventory, proximity, reservation, skill, cooldown)
   4. for reservations/transfers: BEGIN IMMEDIATE transaction, claim or return specific error
→ on rejection: emit observation back to brain (e.g. "The engineer is not at the workshop;
   last known location: marketplace") and schedule a replan think (LLM, high priority)
```

Every validation attempt logs to `llm_calls` (`parse_ok`, `schema_ok`) and events
(`action_rejected`), feeding the **action validity** metric.

### 4.4 Long-running actions are async

- `move_to` plans once, then the sim engine completes it at the arrival sim-time.
- `use_object(repair)` claims the object with a reservation until `now + duration`, sets
  `activity=working`; on completion, state mutates and observers nearby get memories.
- **No LLM calls during execution** — the next think happens only on completion/meaningful
  interruption (arrival, failure, new event, player speech).
- While the game client is closed, movement/repairs resolve at their computed sim-times with
  no animation work; only events/memories are written.

---

## 5. NPC Brain (text-only, testable, then wired to the world)

### 5.1 Think triggers → LLM usage

| Trigger | Source | LLM? | Priority |
|---|---|---|---|
| Schedule change (wake, work, sleep) | SimEngine timer | No (Tier 0 utility AI) | low |
| Need threshold (hunger/energy/social) | Needs tick | No (utility AI picks need-satisfying goal) | low |
| Arrived / action completed | Action executor | Only if completion changed something meaningful (e.g. inspect revealed stock=0) | normal |
| Action failed | Validator/executor | **Yes** (replan with observation) | normal |
| World event (machine breaks, fire, new person) — if NPC perceives it (nearby or told) | EventBus perception filter | **Yes** | high |
| Daily planning at wake-up | Schedule | **Yes** (one call) | normal |
| Player starts talking / sends message | Dialogue API | **Yes** (preempts queue) | highest |
| NPC↔NPC conversation could change goal/relationship/belief | Conversation generator | **Yes** (single call for whole exchange) | normal |
| Routine greeting / small talk | Template | No (Tier 0) | low |

**Priority queue:** `heapq` keyed by `(-priority, enqueue_time, seq)`. Player dialogue gets an
escalated path: if NPC is idle/talking it interrupts; if mid-action, it finishes the atomic step
or aborts walk and turns to player. **One in-flight think per NPC** — a newer request bumps a
generation counter, stale results are discarded.

### 5.2 The loop (`brain/loop.py`)

```
async def think(npc_id, trigger, observation=None, player_message=None):
  1. perceive(): location, time, nearby npcs/objects, relevant world events since last think,
                 active conversation context
  2. retrieve(): memory.retrieval.search(npc, situation_text, people, k=6)
                 + relationship rows for people present
                 + knowledge rows for relevant fact keys
  3. build context prompt (token-budgeted)
  4. llm = router.generate(purpose, messages, json_schema, allowed_actions)
  5. parse + validate (retry/escalate/safe-default)
  6. execute via WorldService (returns observation)
  7. observe + remember: write episodic memory (importance from rules)
     update relationships/mood/personality via RuleEngine
     update knowledge from direct observation
     record events, log llm_call
```

### 5.3 Prompt layout (order + token budget)

Stable prefix first (enables prompt caching), dynamic tail last:

| # | Block | Contents | ~tokens |
|---|---|---|---|
| 1 | System rules | role, JSON only, never invent actions/objects, one action | 100 |
| 2 | Identity & personality | name, profession, age, background, traits (numeric), values, fears, speech style, mood | 250 |
| 3 | Today's goals & needs | long-term goals, today's plan, current goal, needs (energy/hunger/social/money) | 150 |
| 4 | Situation | Day/time, place, nearby people/objects, what just happened / player speech | 250 |
| 5 | Relevant memories | 5–8 one-liners: `- Day 4: ...` | 500 |
| 6 | Relationships | people present: trust/affection/respect/familiarity + note | 150 |
| 7 | Available actions + params | generated from allowed list with short descriptions | 400 |
| 8 | Output format | exact JSON schema + one example | 120 |
| — | Response allowance | max_tokens | 250 |

- Token estimator: char/4 heuristic (no tokenizer dependency needed for v1); hard-trim
  memories first, then nearby list, then situation detail.
- Conversation mode uses a variant: last 4–6 turns of dialogue replace "recent events", adds
  `[PLAYER SAID]` and instructs: reply in character **and** optionally emit an action
  (`say` is implicit in reply; action can be `move_to`, `use_object`, etc.).
- Prompt templates live in `brain/prompts/{decision,dialogue,npc_npc,planning,summarise}.txt`
  with a `PROMPT_VERSION` recorded in `llm_calls` for reproducibility.

### 5.4 Dialogue path (player ↔ NPC)

```
POST /api/dialogue/start {npc_id}
  → server checks proximity (client sends player pos or server tracks it), creates session,
    pauses NPC routine politely (if walking, stops at safe tile; if busy, queues "acknowledge")
  → returns {session_id, npc_id, greeting?}
POST /api/dialogue/message {session_id, text}
  → retrieve memories involving player + topic; load relationship
  → dialogue prompt → LLM (fast provider, streaming if supported)
  → response JSON: {"reply": "...", "action": {...}|null, "mood": "..."}
  → validate action; execute (e.g. move_to cabinet) while reply already sent
  → store episodic memory + update trust/mood via rules
  → return {reply, action_taken, speech: {text, animation}}
POST /api/dialogue/end {session_id}
  → write conversation summary memory, release NPC to routine
```

For snappiness: short replies (≤2 sentences default), small prompt, highest-priority queue
slot, optional streaming over WS (`dialogue_delta` frames), max 1 action per turn.

### 5.5 Memory system details

**Write path:** every meaningful outcome creates an episodic memory with rule-based importance:

| Event | Base importance |
|---|---|
| Greeting / routine small talk | 0.15 |
| Completed task / repair | 0.55 |
| Promise made / fulfilled | 0.70 |
| Resource ran out / stock zero | 0.80 |
| Conflict / argument / promise broken | 0.85 |
| Player-originated significant fact | 0.65 |
| Direct observation of problem | 0.70 |
| Summary (consolidated) | 0.60 (type=`summary`) |

Modifiers: goal-relevant +0.15, involves player +0.10, first time meeting +0.2, clamp 0..1.
Optional Tier-1 classifier for free-form events (off by default to save calls).

**Retrieval (`memory/retrieval.py`):**
```
candidates = FTS5 keyword match over text + people/entity match + recent N (e.g. 30)
score = 0.25*recency + 0.35*importance + 0.40*relevance
recency   = exp(-ln2 * hours_since_last_access / 48)      # half-life 48 sim hours
relevance = weighted keyword overlap (named entities ×2, topic words ×1)
            + 0.30 if interlocutor in people
            + 0.30 * cosine(embedding)   # Phase 5+ optional
boost     = +0.10 if memory.sim_min within last 2 sim hours
take top k=6 after dedupe (MMR or near-duplicate text check)
on retrieval: update last_accessed_sim_min, access_count += 1 (async, outside prompt path)
```

**Consolidation (nightly per NPC, during sleep):**
- Group recent episodic memories (last 1–3 sim days) by `(topic, people)` clusters.
- v1: template summary ("X repeatedly helped with Y"); v2 optional single small-LLM call.
- Insert `type='summary'` memory with `source_memory_ids_json` pointing to originals.
- **Originals are never deleted or edited.** Summaries are marked so drift is bounded.
- Also triggers relationship note refresh and knowledge confidence reinforcement.

### 5.6 Personality stability

- Static profile injected into every prompt from DB (never trusted to model memory).
- Dynamic changes only via `RuleEngine`:
  - trust/affection/respect ± small deltas per event type (help +0.05, broken promise −0.15),
    clamped to 0..1.
  - mood shift from event emotion + decay toward baseline every sim hour.
  - traits ± 0.02 per significant event, capped per-day cumulative change (±0.05/day).
- LLM may output `suggested_self_change` but server applies only whitelisted rules and logs
  `personality_changed` events with before/after for audit and the consistency metric.

---

## 6. LLM Router (cost, failover, reliability)

### 6.1 Config (`config/llm.yaml`)

```yaml
providers:
  groq:
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
    model: llama-3.1-8b-instant
    limits: {rpm: 30, rpd: 14400, tpm: 6000, tpd: 500000}
    json_mode: true
  cerebras:
    base_url: https://api.cerebras.ai/v1
    api_key_env: CEREBRAS_API_KEY
    model: llama3.1-8b
    limits: {rpm: 5, rpd: 1000, tpm: 30000, tpd: 1000000}
    json_mode: true
  openrouter:
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    model: $OPENROUTER_FREE_MODEL
    limits: {rpd: 50}
  gemini:
    base_url: https://generativelanguage.googleapis.com/v1beta
    api_key_env: GEMINI_API_KEY
    model: gemini-2.0-flash
  ollama:
    base_url: http://localhost:11434/v1
    model: qwen2.5:1.5b-instruct
    limits: {concurrency: 1}

routing:
  dialogue:      [groq, cerebras, openrouter, ollama]
  decision:      [groq, cerebras, openrouter, ollama]
  npc_npc:       [groq, cerebras, ollama]
  planning:      [groq, cerebras, ollama]
  summarise:     [ollama, cerebras]
  importance:    [ollama]
  classify:      [ollama]

budget:
  max_cloud_calls_per_sim_day: 150
  max_cloud_tokens_per_sim_day: 250000
  reserve_ratio_for_dialogue: 0.25   # background thinking stops using cloud when below reserve
  offline_catchup_max_calls: 20
```

All provider/model/limit values live here, never in code. `.env` holds keys only.

### 6.2 Router behavior

1. Purpose → ordered provider list. Skip provider if: cooldown active (after 429/5xx), RPM/TPM
   sliding window full, daily budget exhausted, or sim-day cloud budget hit (background jobs).
2. Acquire per-provider semaphore → call with timeout (dialogue 10s, background 30s).
3. On 429: set cooldown from `Retry-After` or 60s, record, try next provider. On timeout/5xx:
   try next.
4. Response: measure latency, tokens (provider usage if present else estimate ~chars/4), write
   `llm_calls` row (attempt, provider, model, success, parse_ok, schema_ok).
5. Parse JSON; on failure → one repair retry on same/next provider; then escalate tier
   (Tier 1 → Tier 2); then Tier 0 safe default.
6. All calls update `provider_usage` atomically so restarts keep quota state.
7. **Tier 0 default behaviors:** schedules, need-driven utility choices, template greetings
   ("Morning, doctor."), fixed responses to trivial events — zero tokens.

### 6.3 Budget math check (from PDF)

Hybrid ~5 LLM decisions/NPC/sim-day × 10 NPCs × ~2.2k tokens ≈ 110k tokens/sim-day.
Groq 0.5M + Cerebras 1M = 1.5M pooled tokens/day → ~13 sim days per real day theoretical;
target ≥ 5 sim days/real day with margin and dialogue reserve.

---

## 7. NPC ↔ NPC Communication, Facts & Rumors

### 7.1 Meeting & conversation

- **Initiation:** explicit `talk_to` action; or SimEngine social opportunity check (proximity
  < 2 tiles, both idle/not urgent, social need above threshold, cooldown passed).
- **Tier 0 small talk:** template exchange (greeting, weather, short check-in) — memory written
  with low importance, tiny familiarity bump. No LLM.
- **Meaningful conversation (LLM):** when initiator has a purpose (goal, fact to share,
  problem, relationship issue, promise). One call produces the whole short exchange:

```json
{
  "turns": [
    {"speaker": "engineer_01", "text": "The hospital supply machine is down again?"},
    {"speaker": "doctor_01", "text": "Yes, since morning. Patients are waiting."},
    {"speaker": "engineer_01", "text": "I'll come after this repair."}
  ],
  "facts_shared": [
    {"from": "doctor_01", "fact_key": "hospital_supply_machine.status", "value": "broken"}
  ],
  "promise": {"from": "engineer_01", "to": "doctor_01", "text": "inspect the supply machine", "due_sim_min": 120},
  "relationship_deltas": [{"from":"doctor_01","to":"engineer_01","trust":0.03,"affection":0.02}]
}
```

- **Validation:** `facts_shared` only accepted if the speaker actually knows that fact
  (`knowledge` table); values snap to canonical `fact_key` registry when possible. Promise
  creates a `promises` row. Deltas capped and applied by RuleEngine.
- **Persistence:** each participant gets their own episodic memory with their own perspective
  ("Engineer said he will look at the machine after his current job"), plus
  `source_type='hearsay'` memories for learned facts (source = speaker, confidence × 0.85,
  hops+1).
- **Acoustic model:** `say` events are heard by NPCs within radius → perception event; if the
  NPC has no active think, queue one (this makes public conversations spread information).

### 7.2 Knowledge & rumors

- Canonical facts registry (YAML/DB): `fact_key`, allowed values / type, initial truth,
  holders. E.g. `player.profession` → free string; `hospital_supply_machine.status` →
  `working|broken`; `shop.stock.fever_medicine` → int.
- `knowledge` row per (npc, fact_key). Direct observation → confidence 1.0, hops 0,
  `source='observation'`. Told → confidence = speaker_conf × 0.85, `source='told'`,
  `source_npc_id`, hops+1.
- **Sharing rule:** an NPC can only tell what it knows; `facts_shared` validated against
  speaker's knowledge. Low-confidence facts may be prefixed as uncertain in prompts.
- **Misinformation (experiment hook):** `is_true` flag allows deliberately false claims; the
  truth table is authoritative in `world_state`/fact registry; metric measures spread of false
  beliefs.
- **Reinforcement/decay:** repeated confirmation bumps confidence toward 1.0 and refreshes
  `last_reinforced`; contradicting observation overwrites belief (with a "belief changed"
  memory). Optional slow confidence decay after N sim-days without reinforcement.

---

## 8. Simulation Engine (clock, schedules, persistence, time-jump)

### 8.1 Clock model

- `sim_min` integer, starts at Day 1 00:00 (sim_min=0). Persisted in `sim_meta` along with
  `sim_speed` (sim minutes per real second, e.g. 60 = 1 real min → 1 sim hour; configurable,
  default slower for play e.g. 10), `paused`, `last_wall_time`.
- Tick loop (every ~0.5s real): advance `sim_min += elapsed_real * speed` while not paused;
  dispatch due timers: action completions, wake timers, schedule boundaries, need thresholds at
  adaptive intervals (needs decay per sim hour, evaluated on schedule boundaries/threshold
  crossings — not per tick).
- **Event-based advancement** for jumps: `next_due = min(next schedule boundary, next timer,
  next need threshold crossing, next promise due, next object reservation expiry)`;
  process that instant, repeat. Empty spans cost nothing.
- **Determinism:** RNG per run (`random.Random(seed)`), tie-break ordering
  `(sim_min, priority, npc_id, event_id)`; no LLM calls in deterministic rules.

### 8.2 Persistence & restart/time-jump

- Every state mutation is committed in the same transaction as its event row.
- `last_wall_time` heartbeat each tick (or every few seconds) + on shutdown.
- On startup: load `sim_meta`; if `last_wall_time` exists, compute real gap, capped by
  `max_offline_sim_min` (config), convert to sim minutes using configured speed; run
  `advance_events(target_sim_min, mode='offline')`.
- Offline mode rules: resolves movement/actions analytically, applies needs/mood decay and
  schedules, fires event-driven thinks **only** for high-priority events and only up to
  `offline_catchup_max_calls`; rest handled with Tier 0 safe behaviors. Nothing is broadcast
  (no clients), everything is still written to events/memories.
- Also supports "server running, game closed": same loop, WS broadcast skipped when no clients.
- Backup: `cp` DB file safe with WAL checkpoint (`PRAGMA wal_checkpoint(TRUNCATE)`) periodic +
  before migrations.

### 8.3 Needs & utility AI (Tier 0)

- Needs (0..1): energy decays ~0.06/sim hour awake, hunger rises ~0.04/hour, social decays
  ~0.03/hour, money only changes by transactions/orders.
- Thresholds: energy<0.25 → go home/sleep; hunger>0.7 → eat (chef/home/shop); social<0.25 →
  seek nearby NPC (small talk). Utility score chooses among needs + scheduled activity +
  current intent.
- Need satisfaction = walk to place + `use_object(eat)`/sleep timer → restores need, writes
  low-importance memory.

---

## 9. HTTP + WebSocket API Contract

### 9.1 REST

| Method | Path | Body / Query | Returns |
|---|---|---|---|
| GET | `/api/health` | — | `{status, sim_min, ws_clients, queue_len}` |
| GET | `/api/world/snapshot` | `?run_id=` | full bootstrap: places, objects, npcs, npc_state, clock, active actions |
| GET | `/api/npcs/{id}` | — | profile + state + relationships + recent memories (debug/inspect) |
| GET | `/api/npcs/{id}/memories` | `?q=` | top retrieved memories for query |
| GET | `/api/npcs/{id}/prompt-preview?trigger=...` | — | last assembled prompt + token estimate (debug) |
| POST | `/api/dialogue/start` | `{npc_id, player_pos?}` | `{session_id, npc_id}` |
| POST | `/api/dialogue/message` | `{session_id, text}` | `{reply, action_taken, speech}` (later: streaming WS) |
| POST | `/api/dialogue/end` | `{session_id}` | `{ok}` |
| POST | `/api/player/interact` | `{action, params}` | validated result (non-dialogue player actions) |
| POST | `/api/admin/sim/control` | `{paused?, speed?, advance_min?}` | new clock state |
| POST | `/api/admin/events/inject` | `{type, payload, place_id?}` | event id (e.g. break machine) |
| POST | `/api/admin/scenario/start` | `{scenario_id, seed, days?}` | run_id |
| GET | `/api/admin/llm/usage` | — | per-provider usage today + budget remaining |
| GET | `/api/admin/metrics` | `?run_id=` | latest metrics snapshot |
| POST | `/api/brain/decide` | internal contract (n8n adapter) | `{decision}` |

Admin endpoints bind to localhost by default and can be guarded by a shared header token.

### 9.2 WebSocket `/ws/world`

Envelope: `{"v":1,"type":"...","ts":1712345678,"payload":{...}}`

**Server → client**
- `snapshot` — same as REST snapshot on connect.
- `clock` — `{sim_min, sim_time_text, speed, paused}` (every few sim minutes / on change).
- `npc_action` — `{npc_id, action, plan}` e.g. path waypoints + speed + ETA for `move_to`, or
  `{type:'gesture', gesture:'wave'}`.
- `npc_said` — `{npc_id, text, place_id, emotion}` (client animates + TTS).
- `dialogue_turn` — `{session_id, speaker, text, delta?}` (supports streaming chunks).
- `object_state` — `{object_id, state, place_id}`.
- `event_fx` — visual effects (machine spark, item transfer).
- `npc_snapshot` — periodic corrective state for interpolation drift.

**Client → server**
- `player_move` — `{tile_x, tile_y}` (optional; server validates/updates player presence).
- `player_interact` — `{target_id, verb}`.
- `talk_start`, `talk_text`, `talk_end` — mirrors dialogue REST over WS if you prefer.
- `pong`.

Client-side: Godot shows positions by interpolating `npc_action` plans; on `snapshot` it resets.

---

## 10. Challenge → Solution Matrix

| # | Challenge | Solution in this plan | Guardrail / test |
|---|---|---|---|
| 1 | LLM returns invalid JSON | JSON mode + Pydantic + 1 repair retry + tier escalation + safe `wait` default | action validity ≥ 95% over 50 test dialogues |
| 2 | Hallucinated targets/actions | Dynamic allowed-action list; alias→canonical id resolution; reject with explanatory observation | validator unit matrix; 0 executed unknown ids |
| 3 | Cost / rate limits | Hybrid triggers (Tier 0 most of the time), token estimates, per-provider quota ledger, budget guard with dialogue reserve, prompt prefix caching | router sim tests with fake 429s; budget test phase 5 |
| 4 | Latency in dialogue | Priority preemption, small prompts, fast provider, streaming, short replies, local fallback | dialogue p50/p95 latency metrics |
| 5 | Personality drift | Data in DB injected every call; rule-based bounded changes; audit events | consistency probe suite per NPC |
| 6 | Memory overflow / poor recall | FTS5 candidates + recency/importance/relevance scoring + top-k + nightly consolidation (originals kept) | retrieval unit tests; memory accuracy probes |
| 7 | Contradictory beliefs / rumors | `knowledge` table with confidence/source/hops; sharing validated against speaker's beliefs; direct observation overrides | propagation scenario assertions |
| 8 | Shared resource races | `BEGIN IMMEDIATE` claim + reservation timeout on `world_objects`/inventory | concurrency test: two NPCs last medicine |
| 9 | Duplicate/stale thinks | Per-NPC generation counter + single in-flight think + priority dedupe | scheduler unit tests |
| 10 | Persistence & offline time-jump | Transactional events + heartbeat anchor + event-based advance + offline LLM cap | restart after 3 sim-day jump consistency test |
| 11 | Long actions blocking | Async action plans resolved by timers; no LLM per step | doctor walk repair path test |
| 12 | NPC busy when player talks | Preemption rules + polite ack/queue | dialogue start while NPC working test |
| 13 | Testing emergent behavior | FakeLLM provider + fixture scripts + seeded scenarios + event log + metrics CLI | CI runs deterministic scenario suite |
| 14 | Debuggability | prompt preview endpoint, `llm_calls` audit, trace ids, structured logs, dashboard | inspect any decision from event id |
| 15 | n8n bottleneck risk | Brain behind HTTP contract; default Python implementation; n8n adapter optional | swap backend without touching world server |
| 16 | Free-tier terms / data privacy | Fictional NPC data only; config-driven providers; local Ollama fallback; no secrets in repo | `.env.example`, `.gitignore` audit |

---

## 11. Phased Execution Plan (build order + exit tests)

Estimates mirror the PDF (part-time). Each phase ends with a **demoable exit test**; do not
start the next phase until it passes.

### Phase 0 — Foundations (≈1 week)

**Goal:** toolchain works, repo skeleton boots, providers answer.

Backend tasks:
1. Create repo structure + `pyproject.toml` (FastAPI, uvicorn, sqlalchemy, alembic, httpx, pydantic-settings, pytest, pytest-asyncio, pyyaml).
2. `config/simulation.yaml`, `config/llm.yaml`, `.env.example`, `.gitignore` (exclude `.env`, `*.db*`).
3. `app/config.py` settings loader; `app/main.py` with `/api/health` and lifespan hooks.
4. `scripts/smoke_providers.py`: send one prompt to Groq, Cerebras, OpenRouter (if key), Ollama; print reply + latency + validity.
5. Install Ollama, pull `qwen2.5:1.5b-instruct`.
6. Initialize Alembic + SQLite with pragmas; `scripts/seed_db.py` placeholder.
7. Set up Godot 4 project shell (separate) and git subfolder `client/`.

**Exit test:** one script returns valid JSON replies from Groq, Cerebras, and local Ollama; server `GET /api/health` returns OK.

### Phase 1 — One intelligent NPC, text-only (≈2 weeks)

**Goal:** Dr. Alex answers in character, remembers chats, returns valid actions — no game yet.

Backend tasks:
1. **Schema + migrations:** `npcs`, `npc_state`, `memories` (+FTS5 triggers), `relationships`, `events`, `llm_calls`, `provider_usage`, `runs`, `sim_meta`.
2. **Seed:** `seeds/cast.json` with full doctor profile (traits, values, fears, speech style, goals, needs) + `seeds/places.yaml` (hospital, rooms, shop, workshop, market, homes).
3. **MemoryStore + Retrieval:** write episodic memory; importance table; FTS5 candidate query; scoring formula; top-k; retrieval updates.
4. **PromptBuilder:** blocks per §5.3; token estimator; `decision` and `dialogue` templates with `PROMPT_VERSION`.
5. **Action catalog + Pydantic schemas + validator** for the full initial action list; unit tests for each precondition.
6. **LLM Router v1:** providers Groq/Cerebras/Ollama + `FakeLLM`; config routing; JSON parse/repair; `llm_calls` logging; simple failover on 429/timeout.
7. **NPCBrain.loop()** with fake world adapter (in-memory state) so it runs without the full world engine.
8. **Dialogue endpoints/CLI:** `scripts/chat_doctor.py` replays a text conversation; or `POST /api/dialogue/*` with sessions in DB/table.
9. **Rule engine v1:** relationship deltas + mood updates on conversation events.
10. **Test suite:** 50 scripted conversations (fixtures with FakeLLM + a handful of live smoke tests); measure valid JSON/schema rate, in-character heuristic, memory recall probes (tell fact in turn 1, ask later).

**Exit test:** ≥ 95% of 50 scripted conversations produce valid schema decisions, stay in character, and recall earlier stated facts on later turns; every call logged in `llm_calls`.

### Phase 2 — World, action executor, one visible NPC in Godot (≈2–3 weeks)

**Goal:** doctor has a body; full medicine task works end-to-end in 2D town.

Backend tasks:
1. **Map module:** tile grid (60×40 or similar) loaded from YAML/JSON matching Godot tilemap; walkability; A* (8-dir or 4-dir) + path smoothing; movement ETA calculation.
2. **WorldService + transactions:** state reads/writes with write lock; `BEGIN IMMEDIATE` reservations; inventory transfer helpers.
3. **Objects & places seed:** hospital rooms, `medicine_cabinet` (stock), `hospital_supply_machine` (working/stock), workshop, shop; affordances.
4. **Action executor handlers** for all actions in §4.1; async action plans via SimEngine timers (minimal timer loop can exist before full clock); observations on completion/failure.
5. **Event journal + EventBus + WS hub:** `/ws/world` broadcast; REST `/api/world/snapshot`, `/api/npcs/{id}`; speech events with nearby-hearing perception.
6. **Dialogue path wired to real world:** player speaks → doctor chooses `move_to` cabinet → `inspect` → `pick_up` → `move_to` room 2 → `give` → memory write; each step observed back.
7. **Godot client handshake:** connect WS, receive snapshot, render doctor/npc movement interpolation, player controller, text chat box sending dialogue REST. (Client is thin; contract is §9.)
8. **Prompt preview endpoint** for debugging; trace id in logs.

**Exit test:** Doctor Experiment — player tells doctor "The patient in room 2 needs medicine"; doctor walks to cabinet, picks up medicine, treats patient — succeeds ≥ 9/10 runs without manual fixes; visible live in Godot.

### Phase 3 — Autonomy: clock, schedules, needs, triggers, replanning (≈2 weeks)

**Goal:** doctor lives without the player.

Backend tasks:
1. **SimEngine clock:** `sim_min`, speed, pause, heartbeat persistence, tick loop; timer registry (action completions, wake timers).
2. **Schedules:** `schedules` table/seed (sleep 23:00–07:00 at home, work 07:00–19:00 at hospital, eat breaks); boundary events dispatch Tier 0 actions.
3. **Needs + utility AI:** decay rates, threshold triggers, eat/sleep/socialize actions restoring needs; all Tier 0.
4. **ThinkScheduler:** priority queue + worker pool + generation counter + dedupe + player preemption.
5. **Triggers:** event perception (nearby/ told), action failure → replan think, daily planning call at wake-up (`planning` prompt → today's 3 priorities stored in state), meaningful-completion think.
6. **Failure handling:** rejected/failed actions → observation → replan; retry loop guard (max 2 consecutive failures → `wait` + log).
7. **Metrics hooks:** calls/sim-day, tokens/sim-day, action validity.

**Exit test:** Leave the town running alone for 1 simulated day; doctor follows a believable schedule (wake→work→breaks→sleep), completes daily plan, and solves one injected problem (e.g., low stock noticed → inspects/reorders) with no player input.

### Phase 4 — Two NPCs, communication, knowledge/rumors (≈2 weeks)

**Goal:** information and cooperation emerge without player.

Backend tasks:
1. Seed engineer profile + schedule + place (workshop); same brain, zero new workflow code.
2. **NPC↔NPC conversation engine:** meeting trigger (proximity, social need, cooldown, no urgent task), Tier 0 templates vs LLM whole-exchange prompt; transcript validation (speaker knows facts); promise creation; relationship deltas.
3. **KnowledgeService:** facts registry, `knowledge` table, observation writes, hearsay write with confidence/hop rules, prompt injection of relevant beliefs, sharing validation.
4. **Hearing/perception:** `say` events create perceptions for nearby NPCs; queue think.
5. **Promise lifecycle:** due times, fulfillment check via events/state, broken-promise trust penalty + memory + mood.
6. **Shared problem scenario:** inject `hospital_supply_machine` broken; engineer/doctor discover, talk, promise, repair (`use_object repair` needs wrench + engineer skill + 30 sim-min reservation).
7. **Experiment harness v1:** scenario YAML + assertions; runner headless `simulate.py --scenario broken_machine --days 2 --seed 42`; compare three configs: no communication / comm without persistent memory / comm with memory.

**Exit test:** In 10 seeded runs, info passes from one NPC to the other (verified in `knowledge` + memories) and broken-machine resolution rate is measurably higher with communication + persistent memory; player-told fact ("I am an engineer") reaches the engineer secondhand by next sim day and engineer greets player accordingly in the demo scenario.

### Phase 5 — Ten-NPC society, router hardening, memory at scale (≈3–4 weeks)

**Goal:** full cast runs 5 sim-days inside free-tier budget.

Backend tasks:
1. Add remaining 8 roles (`shopkeeper, farmer, teacher, student, mechanic, chef, police, journalist`) with distinct profiles, schedules, homes/workplaces, interdependent goals/needs (chef←farmer, doctor←shopkeeper, mechanic←engineer, journalist←rumors).
2. **Special behaviors via data/affordances:** shop ordering (shopkeeper `use_object order_stock` with money/stock), chef cooking (ingredients), police patrol/investigate incidents, teacher class, student attends, farmer crop growth timers, journalist asks questions (conversation trigger on new facts/events).
3. **Router v2:** full failover, persisted sliding-window quota (`provider_usage`), cooldown on 429, budget guard + dialogue reserve, tier escalation, prompt prefix caching where provider supports, per-purpose routing tuning.
4. **Memory at scale:** consolidation nightly (summary rows, originals kept), dedupe, retrieval weights tuning from tests, optional embeddings later.
5. **Rumors:** multi-hop spread with confidence decay; journalist amplification; world truth table for experiments.
6. **Prompt/token optimization:** measure tokens/decision, trim blocks, cap nearby lists, compress memory one-liners.
7. **Dashboard (simple HTML/HTMX or Streamlit):** sim clock, queue length, tokens today per provider, budget remaining, active actions, recent errors, action validity, events feed.
8. **Scenario test suite:** 10-NPC daily life 5 sim-days headless; consistency probes per NPC (interview or scripted questions answered by LLM or rubric → check traits); zero crashes.

**Exit test:** Town runs 5 simulated days within budget (≤ configured cloud call/token caps), no crashes, every NPC's behaviour consistent with its profile on probe suite.

### Phase 6 — Persistence, recovery, time-jump (≈1–2 weeks)

**Goal:** world survives restarts and closed game.

Backend tasks:
1. Verify all mutations transactional with event rows; shutdown hook saves `sim_meta` + in-flight actions serialized.
2. **Startup recovery:** detect gap from `last_wall_time`, cap, run offline event-based `advance_to` respecting `offline_catchup_max_calls`.
3. **In-flight action serialization:** active plans resume or resolve analytically on load; reservations expiry handling.
4. Offline mode policy: no broadcasts, rules-first, cap LLM; scenario tests for 1-hour, 8-hour, 3-day gaps.
5. Backup script + docs (`scripts/backup_db.sh`).

**Exit test:** Simulate 3-day jump (pause process, advance wall clock/meta, restart): NPC states, relationships, needs, events and memories are consistent and plausible; no duplicate/lost events; seed reproducibility holds for rules-only offline spans.

### Phase 7 — Voice, streaming and polish (≈2 weeks)

**Goal:** snappy natural player interaction.

Backend tasks:
1. Streaming dialogue over WS (`dialogue_delta` chunks) if provider supports; fallback to full reply; short replies.
2. STT adapter endpoint/interface (client sends audio or text; choose service e.g. Whisper via Groq/faster-whisper local — per open decision) and TTS interface (client-side or backend; per-NPC voice profile in DB `voice_id`).
3. Conversation polish: interjections, turn-taking animation hints, dialogue end summaries.
4. Playtest with friends; fix failures from logs; tune latency p95.

**Exit test:** New player walks up to any NPC, speaks, gets in-character spoken reply in a few seconds; conversation stored and recalled next session.

### Phase 8 — Research experiments and write-up (ongoing)

**Goal:** measurable, reproducible research output.

Backend tasks:
1. Scenario pack for experiments (independent intelligence, collective intelligence, behavioural evolution, model size comparison, memory ablation).
2. Metrics calculators + report generator (`metrics.json`, CSV summaries, plots from events/llm_calls).
3. Fixed seeds, config hashes, `PROMPT_VERSION` in run metadata; rerun scripts.
4. Ablations via config flags: memory off / short / full retrieval; comm off/on; model tier mapping.
5. Document results honestly + failure analysis; publish code.

**Exit test:** Each experiment has ≥ N repeated seeded runs, defined metrics, stored artifacts, and a documented conclusion.

---

## 12. Test Strategy

- **Unit:** validator matrix, memory scoring, needs math, router failover with fake 429/timeouts, FTS retrieval, reservation concurrency (`asyncio.gather` two claims on last medicine).
- **Deterministic scenario tests (CI):** `FakeLLM` provider fed scripted JSON responses per prompt purpose; full world loop runs headless in milliseconds; assertions on events/memories/state. Seed scenarios: `medicine_task`, `broken_machine`, `player_engineer_rumor`, `offline_jump`.
- **Property/regression:** prompt snapshot tests (any prompt change is visible in diff); schema snapshot tests.
- **Live smoke (manual/weekly):** small token-aware scripts hitting real providers with 3–5 prompts to verify keys/limits/model names still valid.
- **Metrics computed automatically from DB:** action validity, JSON validity, calls/tokens per sim day, knowledge propagation hops/time, task completion, relationship drift, latency p50/p95, queue wait.

---

## 13. Immediate Next 7 Days (concrete checklist)

1. **Day 1:** repo skeleton, `pyproject.toml`, config files, `.env.example`, git init; install Ollama + pull `qwen2.5:1.5b-instruct`; create Groq/Cerebras keys.
2. **Day 2:** `scripts/smoke_providers.py` working for Groq, Cerebras, Ollama (print JSON validity + latency).
3. **Day 3:** FastAPI app with `/api/health`, lifespan stub; Alembic init; SQLite pragmas; `docker`/run instructions not needed.
4. **Day 4:** models + migration for `npcs, npc_state, places, memories(+FTS), relationships, events, llm_calls, provider_usage, sim_meta`; seed doctor + places.
5. **Day 5:** memory store/retrieval + prompt builder + action catalog schemas + validator; unit tests.
6. **Day 6:** LLM router v1 (Groq/Cerebras/Ollama + FakeLLM) with JSON parse/retry + logging; `FakeLLM` fixtures.
7. **Day 7:** text-only doctor loop + `chat_doctor.py`; run 10 conversations; measure valid JSON rate; fix prompt issues. → This is the seed of Phase 1 exit test.

---

## 14. Open Decisions to Resolve During Build (from PDF)

| Decision | When to decide | Default in this plan |
|---|---|---|
| Exact main model for dialogue vs planning | End of Phase 1 after testing 2–3 models on our prompts | Groq 8B for dialogue, escalate bigger model on failures |
| STT/TTS service | Phase 7 (can stub text until then) | Local faster-whisper STT + OS/client TTS; revisit cloud |
| Brain in n8n vs Python | Phase 1 spike | Python brain behind HTTP contract; n8n adapter optional |
| Second machine / rented GPU | Phase 5+ if budgets bind | Stay Mac + free APIs + local Ollama fallback |
| Embeddings for relevance | Phase 5 if keyword retrieval misses | Optional `sentence-transformers` / provider embeddings stored as BLOB |

---

## 15. Definition of Done for v1 (matches PDF "first release")

- 1 town, 10 NPCs, 2D top-down Godot client, player walks in and talks freely (text, then voice).
- Server-owned persistent world that continues when client is closed and survives restarts with time-jump.
- Hybrid intelligence: routine behaviour costs zero tokens; LLM decisions valid ≥ 95%; all calls logged.
- Emergent chains (machine breakdown → engineer/mechanic/doctor/shopkeeper/journalist) emerge from data, not scripts.
- Information spreads secondhand ("player is an engineer" reaches engineer) with source/confidence tracking.
- 5 simulated days inside free-tier budget with dashboard + metrics + reproducible scenario runs.
