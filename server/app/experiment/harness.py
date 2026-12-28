from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.brain.loop import NPCBrain
from app.brain.world_adapter import DBWorldAdapter
from app.communication.bundle import set_session_services
from app.communication.config import CommConfig
from app.config import SERVER_ROOT
from app.db.fts import ensure_fts
from app.db.models import Base, Conversation, Event, Knowledge, Memory, NPC, Promise, WorldObject
from app.llm.providers.fake import FakeLLMProvider
from app.llm.router import LLMRouter
from app.sim.clock import SimClock
from app.sim.engine import SimEngine
from app.world.state import WorldService
from scripts.seed_db import seed_session

SCENARIOS_DIR = SERVER_ROOT / "scenarios"

MODE_SETTINGS: dict[str, dict[str, Any]] = {
    # No communication: no meetings, no sharing, no persistent beliefs.
    "no_comm": {"enabled": False, "persistent_memory": False},
    # Communication without persistent memory: meetings happen (small talk),
    # but no facts/promises are stored or injected.
    "comm_no_memory": {"enabled": True, "persistent_memory": False},
    # Full Phase 4: communication + persistent knowledge/memories/promises.
    "full": {"enabled": True, "persistent_memory": True},
}


@dataclass
class Scenario:
    name: str
    description: str
    days: int = 2
    start_sim_min: int = 540
    tick_size_min: int = 30
    inject_events: list[dict[str, Any]] = field(default_factory=list)
    player_dialogues: list[dict[str, Any]] = field(default_factory=list)
    assertions: list[dict[str, Any]] = field(default_factory=list)


def load_scenario(name_or_path: str | Path) -> Scenario:
    path = Path(name_or_path)
    if not path.exists():
        path = SCENARIOS_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Scenario not found: {name_or_path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Scenario(
        name=str(raw.get("name") or path.stem),
        description=str(raw.get("description") or ""),
        days=int(raw.get("days", 2)),
        start_sim_min=int(raw.get("start_sim_min", 540)),
        tick_size_min=int(raw.get("tick_size_min", 30)),
        inject_events=list(raw.get("inject_events") or []),
        player_dialogues=list(raw.get("player_dialogues") or []),
        assertions=list(raw.get("assertions") or []),
    )


class DeterministicTownProvider(FakeLLMProvider):
    """Deterministic stand-in for the local model used by headless experiments.

    Decisions are derived from the rendered prompt only (like a tiny model):
    Leo repairs a broken machine once he knows about it (directly or through a
    promise), the doctor inspects a broken machine if it is nearby, and other
    situations fall back to a short wait. Planning gets fixed priorities.
    """

    def __init__(self) -> None:
        super().__init__(
            name="harness",
            model="deterministic-town-v1",
            tier=1,
            handler=self._handle,
        )

    def _handle(self, messages: list[dict[str, str]]) -> str:
        content = str(messages[-1].get("content", ""))
        lower = content.lower()
        if "top 3 priorities" in lower:
            return json.dumps(
                {
                    "priorities": ["Keep the town running", "Help neighbours", "Rest tonight"],
                    "summary": "A steady day in Amberbrook.",
                }
            )
        if "talking to the player" in lower:
            return json.dumps(
                {
                    "reply": "Hello! Good to see you around town.",
                    "mood": "calm",
                    "action": None,
                }
            )
        if "[participants]" in lower or "npc-to-npc conversation" in lower:
            return self._npc_exchange(content)
        return self._decision(content)

    def _npc_exchange(self, content: str) -> str:
        match_a = re.search(r"^A:\s*([^\s|]+)", content, re.M)
        match_b = re.search(r"^B:\s*([^\s|]+)", content, re.M)
        a_id = match_a.group(1).strip() if match_a else "npc_a"
        b_id = match_b.group(1).strip() if match_b else "npc_b"
        return json.dumps(
            {
                "topic": "town chat",
                "turns": [
                    {"speaker": a_id, "text": "Good to see you.", "facts": []},
                    {"speaker": b_id, "text": "Likewise, take care.", "facts": []},
                ],
                "promise": None,
                "warmth": 0.1,
                "note": None,
            }
        )

    def _decision(self, content: str) -> str:
        name_match = re.search(r"^Name:\s*(.+)$", content, re.M)
        name = name_match.group(1).strip() if name_match else ""
        inv_match = re.search(r"^Inventory:\s*(\{.*\})\s*$", content, re.M)
        try:
            inventory = json.loads(inv_match.group(1)) if inv_match else {}
        except json.JSONDecodeError:
            inventory = {}
        nearby_match = re.search(r"^Nearby objects:\s*(.+)$", content, re.M)
        nearby_raw = nearby_match.group(1).strip() if nearby_match else ""
        if nearby_raw.lower() == "none":
            nearby_raw = ""
        nearby = {tok.strip() for tok in nearby_raw.split(",") if tok.strip()}
        nearby_ids = {tok.split(" ")[0] for tok in nearby}

        known_line = ""
        for line in content.splitlines():
            if line.strip().startswith("- hospital_supply_machine"):
                known_line = line
                break
        machine_broken = '"working": false' in known_line

        target_obj = "hospital_supply_machine"
        if name == "Leo" and target_obj in known_line and machine_broken:
            has_promise = "repair:hospital_supply_machine" in content
            knows_broken = "machine:hospital_supply_machine:broken" in content
            if has_promise or knows_broken:
                if target_obj in nearby_ids:
                    if inventory.get("wrench", 0) > 0:
                        return json.dumps(
                            {
                                "action": "use_object",
                                "object": target_obj,
                                "use": "repair",
                                "reason": "Keep my promise and repair the broken supply machine.",
                                "next_intent": None,
                            }
                        )
                    return json.dumps(
                        {
                            "action": "say",
                            "message": "The hospital supply machine is broken and I need my wrench to fix it.",
                            "reason": "Need the right tool for the repair.",
                            "next_intent": None,
                        }
                    )
                return json.dumps(
                    {
                        "action": "move_to",
                        "target": target_obj,
                        "reason": "Go to the broken hospital supply machine.",
                        "next_intent": "use_object hospital_supply_machine repair",
                    }
                )
        if name == "Dr. Nora" and machine_broken and target_obj in nearby_ids:
            return json.dumps(
                {
                    "action": "inspect",
                    "object": target_obj,
                    "reason": "Check the broken hospital supply machine.",
                    "next_intent": None,
                }
            )
        return json.dumps(
            {
                "action": "wait",
                "duration_min": 5,
                "reason": "Nothing urgent to do right now.",
                "next_intent": None,
            }
        )


def _make_engine_and_session(db_path: Path):
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = SessionLocal()
    seed_session(session)
    return engine, session


def _evaluate_assertion(
    assertion: dict[str, Any],
    *,
    session: Session,
    player_replies: list[dict[str, Any]],
) -> tuple[bool, str]:
    kind = str(assertion.get("type") or "")
    if kind == "knowledge":
        npc_id = assertion.get("npc_id")
        fact_key = assertion.get("fact_key")
        row = session.scalar(
            select(Knowledge).where(
                Knowledge.npc_id == npc_id,
                Knowledge.fact_key == fact_key,
                Knowledge.active == 1,
            )
        )
        ok = row is not None
        detail = (
            f"knowledge {npc_id} has {fact_key} "
            f"(confidence={row.confidence if row else None}, hops={row.hops if row else None}, "
            f"source={row.source_type if row else None})"
        )
        return ok, detail
    if kind == "knowledge_hearsay":
        npc_id = assertion.get("npc_id")
        fact_key = assertion.get("fact_key")
        min_hops = int(assertion.get("min_hops", 1))
        row = session.scalar(
            select(Knowledge).where(
                Knowledge.npc_id == npc_id,
                Knowledge.fact_key == fact_key,
                Knowledge.active == 1,
            )
        )
        ok = (
            row is not None
            and row.source_type == "hearsay"
            and int(row.hops or 0) >= min_hops
            and row.source_npc_id is not None
        )
        # Verify the receiving NPC also has a corresponding hearsay memory.
        mems = list(
            session.scalars(
                select(Memory).where(Memory.npc_id == npc_id, Memory.source_type == "hearsay")
            )
        )
        keyword = str(assertion.get("memory_contains") or "").lower()
        mem_ok = any(
            (not keyword or keyword in (m.text or "").lower())
            for m in mems
        )
        ok = ok and mem_ok
        detail = (
            f"knowledge_hearsay {npc_id} <- {fact_key}: row="
            f"{'yes' if row is not None else 'no'}"
            f" source={getattr(row, 'source_type', None)} hops={getattr(row, 'hops', None)} "
            f"from={getattr(row, 'source_npc_id', None)} confidence={getattr(row, 'confidence', None)} "
            f"hearsay_memories={len(mems)}"
        )
        return ok, detail
    if kind == "object_working":
        obj_id = assertion.get("object_id")
        obj = session.get(WorldObject, obj_id)
        state = json.loads(obj.state_json or "{}") if obj is not None else {}
        ok = bool(state.get("working", False))
        return ok, f"object {obj_id} working={state.get('working')} repaired_at={state.get('repaired_at_sim_min')}"
    if kind == "promise_status":
        task_key = assertion.get("task_key")
        status = assertion.get("status", "fulfilled")
        rows = list(session.scalars(select(Promise).where(Promise.task_key == task_key)))
        ok = any(p.status == status for p in rows)
        return ok, f"promise {task_key} -> {[p.status for p in rows]} (expected {status})"
    if kind == "memory":
        npc_id = assertion.get("npc_id")
        contains = str(assertion.get("contains") or "").lower()
        rows = list(session.scalars(select(Memory).where(Memory.npc_id == npc_id)))
        ok = any(contains in (m.text or "").lower() for m in rows)
        return ok, f"memory {npc_id} contains {contains!r}: {ok}"
    if kind == "greeting":
        npc_id = assertion.get("npc_id")
        contains = str(assertion.get("contains") or "engineer").lower()
        replies = [r for r in player_replies if r.get("npc_id") == npc_id]
        ok = any(contains in (r.get("reply") or "").lower() for r in replies)
        return ok, f"greeting {npc_id} contains {contains!r}: {[r.get('reply') for r in replies]}"
    return False, f"unknown assertion type {kind!r}"


async def run_scenario(
    scenario_name: str | Path,
    *,
    days: int | None = None,
    seed: int = 42,
    mode: str = "full",
    db_path: str | Path | None = None,
    write_llm_conversations: bool = False,
) -> dict[str, Any]:
    """Run one deterministic scenario and return metrics + assertion results."""
    if mode not in MODE_SETTINGS:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(MODE_SETTINGS)}")
    scenario = load_scenario(scenario_name)
    days = int(days if days is not None else scenario.days)
    random.seed(int(seed))

    if db_path is None:
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp(prefix=f"mohalla_{scenario.name}_"))
        db_file = tmp_dir / f"seed_{seed}.db"
    else:
        db_file = Path(db_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)
        if db_file.exists():
            db_file.unlink()

    engine, session = _make_engine_and_session(db_file)
    clock = SimClock()
    clock.set_sim_min(session, scenario.start_sim_min)
    clock.set_control(session, paused=False, speed=10.0)

    comm_overrides = dict(MODE_SETTINGS[mode])
    comm_overrides["use_llm"] = bool(write_llm_conversations)
    comm_cfg = CommConfig.from_settings(comm_overrides)
    sim = SimEngine(clock=clock, comm_config=comm_cfg)
    set_session_services(session, sim.comm_services)

    provider = DeterministicTownProvider()
    router = LLMRouter(
        providers={"harness": provider},
        routing={
            "planning": ["harness"],
            "decision": ["harness"],
            "dialogue": ["harness"],
            "npc_npc": ["harness"],
        },
    )
    brain = NPCBrain(
        router,
        world_adapter=DBWorldAdapter(WorldService()),
        knowledge=sim.comm_services.knowledge,
        promises=sim.comm_services.promises,
    )
    world = WorldService()

    timeline: list[dict[str, Any]] = []
    for idx, item in enumerate(scenario.inject_events):
        timeline.append(
            {
                "kind": "event",
                "at_min": int(item.get("at_min", scenario.start_sim_min)),
                "order": idx,
                "data": item,
            }
        )
    for idx, item in enumerate(scenario.player_dialogues):
        timeline.append(
            {
                "kind": "dialogue",
                "at_min": int(item.get("at_min", scenario.start_sim_min)),
                "order": 1000 + idx,
                "data": item,
            }
        )
    timeline.sort(key=lambda x: (x["at_min"], x["order"]))
    done_ids: set[int] = set()
    player_replies: list[dict[str, Any]] = []

    async def _run_due(up_to: int) -> None:
        set_session_services(session, sim.comm_services)
        for entry in timeline:
            eid = id(entry)
            if eid in done_ids or int(entry["at_min"]) > up_to:
                continue
            done_ids.add(eid)
            data = entry["data"]
            if entry["kind"] == "event":
                sim.inject_event(
                    session,
                    event_type=str(data.get("type") or "object_broken"),
                    payload=dict(data.get("payload") or {}),
                    place_id=data.get("place_id"),
                    sim_min=int(entry["at_min"]),
                )
            else:
                npc_id = str(data.get("npc_id"))
                message = str(data.get("message") or "")
                current = clock.get_sim_min(session)
                out = await brain.reply_to_player(
                    session,
                    npc_id=npc_id,
                    player_message=message,
                    recent_turns=[],
                    sim_min=current,
                )
                player_replies.append(
                    {
                        "npc_id": npc_id,
                        "message": message,
                        "reply": out.reply,
                        "learned_facts": list(out.learned_facts),
                        "sim_min": current,
                    }
                )
        session.flush()

    start_min = scenario.start_sim_min
    await _run_due(start_min)
    end_min = start_min + days * 1440
    tick = max(1, int(scenario.tick_size_min))
    cur = start_min
    while cur < end_min:
        cur = min(end_min, cur + tick)
        # Advance exactly to cur; step_minutes ticks internally matching tick size.
        await sim.step_minutes(
            session,
            delta_min=cur - clock.get_sim_min(session),
            brain=brain,
            tick_size_min=tick,
            mode="jump",
            broadcast=False,
        )
        await _run_due(clock.get_sim_min(session))

    session.flush()

    conversations = list(session.scalars(select(Conversation).where(Conversation.kind == "npc_npc")))
    promises = list(session.scalars(select(Promise)))
    knowledge_rows = list(session.scalars(select(Knowledge)))
    hearsay_memories = list(
        session.scalars(select(Memory).where(Memory.source_type == "hearsay"))
    )
    events = list(session.scalars(select(Event)))
    obj = session.get(WorldObject, "hospital_supply_machine")
    obj_state = json.loads(obj.state_json or "{}") if obj is not None else {}

    assertion_results = []
    for assertion in scenario.assertions:
        ok, detail = _evaluate_assertion(
            assertion, session=session, player_replies=player_replies
        )
        assertion_results.append({"ok": bool(ok), "detail": detail, "assertion": assertion})

    metrics = {
        "scenario": scenario.name,
        "mode": mode,
        "seed": int(seed),
        "days": days,
        "sim_min_start": start_min,
        "sim_min_end": clock.get_sim_min(session),
        "conversations": len(conversations),
        "promises_created": len(promises),
        "promises_fulfilled": sum(1 for p in promises if p.status == "fulfilled"),
        "promises_broken": sum(1 for p in promises if p.status == "broken"),
        "machine_working": bool(obj_state.get("working", False)),
        "machine_repaired_at_sim_min": obj_state.get("repaired_at_sim_min"),
        "knowledge_rows": len(knowledge_rows),
        "knowledge_transfers": [
            {
                "npc_id": row.npc_id,
                "fact_key": row.fact_key,
                "source_type": row.source_type,
                "source_npc_id": row.source_npc_id,
                "hops": row.hops,
                "confidence": row.confidence,
                "learned_sim_min": row.learned_sim_min,
            }
            for row in sorted(knowledge_rows, key=lambda r: (r.learned_sim_min or 0, r.id))
            if (row.hops or 0) > 0 or row.source_type in {"hearsay", "player"}
        ],
        "hearsay_memories": len(hearsay_memories),
        "event_count": len(events),
        "player_replies": player_replies,
        "assertion_results": assertion_results,
        "passed": all(item["ok"] for item in assertion_results),
    }

    session.close()
    engine.dispose()
    return metrics
