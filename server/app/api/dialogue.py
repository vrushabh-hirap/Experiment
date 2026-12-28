from __future__ import annotations

import json
import re

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app.brain.loop import NPCBrain
from app.brain.triggers import PRIORITY_NORMAL
from app.brain.world_adapter import DBWorldAdapter
from app.communication.bundle import default_comm_services, set_session_services
from app.db.models import Conversation, NPC, NPCState, SimMeta
from app.db.session import get_db, get_write_lock
from app.llm.router import LLMRouter
from app.memory.importance import compute_importance
from app.memory.store import MemoryStore
from app.sim.engine import sim_engine
from app.sim.runtime import sim_runtime
from app.world.events import event_bus
from app.world.scheduler import action_scheduler

router = APIRouter(prefix="/api/dialogue", tags=["dialogue"])
_world_adapter = DBWorldAdapter()
_router: LLMRouter | None = None


def get_router() -> LLMRouter:
    """Return the process-wide router so cooldowns and rate limits persist across requests."""
    global _router
    if _router is None:
        _router = LLMRouter()
    return _router


def reset_router() -> None:
    """Clear the cached router (useful for tests and configuration reloads)."""
    global _router
    _router = None


class DialogueStartRequest(BaseModel):
    npc_id: str = Field(..., min_length=1, max_length=64)
    player_pos: dict | None = None

    @field_validator("npc_id")
    @classmethod
    def _clean_npc_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("npc_id must not be empty.")
        return cleaned


class DialogueMessageRequest(BaseModel):
    session_id: int
    text: str = Field(..., min_length=1, max_length=500)

    @field_validator("text")
    @classmethod
    def _clean_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message text must not be empty.")
        return cleaned


class DialogueEndRequest(BaseModel):
    session_id: int


def _dispatch_dialogue_followup(
    npc_id: str,
    *,
    next_intent: str | None,
    observation: str,
    delay_sec: float,
    router: LLMRouter,
) -> None:
    """Hand a dialogue-triggered action chain to the single active scheduler.

    Phase 3's SimRuntime owns autonomous follow-ups while the realtime loop is
    enabled; the legacy Phase 2 chain is kept only for loop-disabled tests.
    """
    intent = (next_intent or "").strip()
    if not intent:
        action_scheduler.cancel(npc_id)
        sim_engine.scheduler.cancel(npc_id)
        return
    if sim_runtime.is_enabled():
        action_scheduler.cancel(npc_id)
        sim_runtime.schedule_followup(
            {
                "npc_id": npc_id,
                "trigger": "meaningful_completion",
                "observation": f"Previous step: {observation}. Next intent: {intent}",
                "priority": PRIORITY_NORMAL,
                "delay_sec": delay_sec,
            }
        )
    else:
        action_scheduler.schedule(npc_id, delay_sec=delay_sec, router=router)


def _get_sim_min(session) -> int:
    row = session.get(SimMeta, "sim_min")
    return int(row.value) if row and row.value is not None else 540


def _advance_sim_min(session, delta: int = 1) -> int:
    row = session.get(SimMeta, "sim_min")
    cur = int(row.value) if row and row.value is not None else 540
    nxt = cur + delta
    if row is None:
        session.add(SimMeta(key="sim_min", value=str(nxt)))
    else:
        row.value = str(nxt)
    return nxt


def _normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.strip().lower()).strip()


def _resolve_npc(session, raw_id: str) -> NPC | None:
    raw = raw_id.strip()
    if not raw:
        return None

    # 1. Exact canonical id (case-insensitive fallback for convenience).
    candidate = session.get(NPC, raw)
    if candidate is None and raw.lower() != raw:
        candidate = session.get(NPC, raw.lower())
    if candidate is not None:
        return candidate

    needle = _normalize_name(raw)
    if not needle:
        return None
    needle_tokens = set(needle.split())
    candidates = list(session.scalars(select(NPC)))

    # 2. Exact normalized id or display name.
    for npc in candidates:
        if _normalize_name(npc.id) == needle or _normalize_name(npc.name) == needle:
            return npc

    # 3. Exact token match against a display name (e.g. "nora" -> "Dr. Nora").
    #    Avoid substring matching: a stray "a" must never resolve to an NPC.
    token_matches = [
        npc for npc in candidates
        if needle_tokens and needle_tokens.issubset(set(_normalize_name(npc.name).split()))
    ]
    if len(token_matches) == 1:
        return token_matches[0]

    # 4. Exact normalized profession match, only when unambiguous.
    profession_matches = [
        npc for npc in candidates
        if _normalize_name(npc.profession) == needle
    ]
    if len(profession_matches) == 1:
        return profession_matches[0]
    return None


def _chunk_reply(text: str, max_words: int = 5) -> list[str]:
    words = text.strip().split()
    if not words:
        return []
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def _turn_taking_animation(mood: str, action_taken) -> str:
    if action_taken is not None and action_taken.action == "gesture" and action_taken.gesture:
        return f"gesture_{action_taken.gesture}"
    if action_taken is not None and action_taken.action == "move_to":
        return "talk_point"
    m = (mood or "neutral").strip().lower()
    if m in {"happy", "cheerful", "grateful"}:
        return "talk_happy"
    if m in {"concerned", "worried", "anxious"}:
        return "talk_concerned"
    if m in {"curious", "focused"}:
        return "talk_nod"
    return "talk_calm"


@router.post("/start")
async def start_dialogue(req: DialogueStartRequest) -> dict:
    async with get_write_lock():
        try:
            with get_db() as session:
                npc = _resolve_npc(session, req.npc_id)
                state = session.get(NPCState, npc.id) if npc is not None else None
                if npc is None or state is None:
                    raise HTTPException(status_code=404, detail=f"NPC '{req.npc_id}' not found.")

                sim_min = _get_sim_min(session)
                convo = Conversation(
                    kind="player_npc",
                    participants_json=json.dumps([npc.id, "player"]),
                    place_id=state.place_id,
                    started_sim_min=sim_min,
                    transcript_json=json.dumps([]),
                )
                session.add(convo)
                session.commit()
                return {
                    "session_id": convo.id,
                    "npc_id": npc.id,
                    "npc_name": npc.name,
                    "voice_id": npc.voice_id or "am_michael",
                    "mood": state.mood,
                    "animation": _turn_taking_animation(state.mood, None),
                }
        except OperationalError as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Database schema is not initialized. Run `python scripts/seed_db.py` "
                    "from EXperiment/server first."
                ),
            ) from exc


@router.post("/message")
async def send_dialogue_message(req: DialogueMessageRequest) -> dict:
    schedule_delay = 0.0
    followup_intent: str | None = None
    dialogue_observation = ""
    try:
        async with get_write_lock():
            with get_db() as session:
                convo = session.get(Conversation, req.session_id)
                if convo is None:
                    raise HTTPException(status_code=404, detail="Dialogue session not found.")
                if convo.ended_sim_min is not None:
                    raise HTTPException(status_code=400, detail="Dialogue session already ended.")

                participants = json.loads(convo.participants_json or "[]")
                npc_id = next((p for p in participants if p != "player"), None)
                if not npc_id:
                    raise HTTPException(status_code=400, detail="Invalid conversation participants.")

                sim_min = _advance_sim_min(session, 1)
                set_session_services(session, default_comm_services())
                transcript: list[dict] = json.loads(convo.transcript_json or "[]")
                recent_turns = [f"{t['speaker']}: {t['text']}" for t in transcript[-6:]]

                text = req.text
                brain = NPCBrain(get_router(), world_adapter=_world_adapter)
                out = await brain.reply_to_player(
                    session,
                    npc_id=npc_id,
                    player_message=text,
                    recent_turns=recent_turns,
                    sim_min=sim_min,
                    total_timeout_sec=20.0,
                )

                transcript.append({"speaker": "player", "text": text, "sim_min": sim_min})
                transcript.append({"speaker": npc_id, "text": out.reply, "sim_min": sim_min})
                convo.transcript_json = json.dumps(transcript)
                session.commit()

                npc_row = session.get(NPC, npc_id)
                voice_id = (npc_row.voice_id if npc_row and npc_row.voice_id else "am_michael")
                animation = _turn_taking_animation(out.mood, out.action_taken)

                response_body = {
                    "reply": out.reply,
                    "action_taken": out.action_taken.model_dump() if out.action_taken else None,
                    "speech": {
                        "text": out.reply,
                        "mood": out.mood,
                        "voice_id": voice_id,
                        "animation": animation,
                    },
                    "voice_id": voice_id,
                    "animation": animation,
                    "provider": out.provider,
                    "used_fallback": out.used_fallback,
                    "learned_facts": list(getattr(out, "learned_facts", []) or []),
                }
                if out.action_taken is not None:
                    state = session.get(NPCState, npc_id)
                    if state is not None:
                        schedule_delay = action_scheduler.delay_for_action(out.action_taken, state)
                    followup_intent = out.action_taken.next_intent
                    dialogue_observation = out.observation or ""
    except BaseException:
        _world_adapter.discard_pending_broadcasts()
        raise

    await _world_adapter.flush_broadcasts()

    # Stream short phrase chunks over WS for snappy UI / TTS start.
    chunks = _chunk_reply(response_body["reply"])
    for idx, chunk in enumerate(chunks):
        await event_bus.publish(
            "dialogue_delta",
            {
                "session_id": req.session_id,
                "npc_id": npc_id,
                "seq": idx,
                "delta": chunk,
                "done": False,
                "voice_id": response_body["voice_id"],
                "mood": response_body["speech"]["mood"],
                "animation": response_body["animation"],
            },
        )
    await event_bus.publish(
        "dialogue_delta",
        {
            "session_id": req.session_id,
            "npc_id": npc_id,
            "seq": len(chunks),
            "delta": "",
            "text": response_body["reply"],
            "done": True,
            "voice_id": response_body["voice_id"],
            "mood": response_body["speech"]["mood"],
            "animation": response_body["animation"],
            "action_taken": response_body["action_taken"],
        },
    )

    if out.action_taken is not None:
        _dispatch_dialogue_followup(
            npc_id,
            next_intent=followup_intent,
            observation=dialogue_observation,
            delay_sec=schedule_delay,
            router=get_router(),
        )

    return response_body


@router.post("/end")
async def end_dialogue(req: DialogueEndRequest) -> dict:
    async with get_write_lock():
        with get_db() as session:
            convo = session.get(Conversation, req.session_id)
            if convo is None:
                raise HTTPException(status_code=404, detail="Dialogue session not found.")
            if convo.ended_sim_min is not None:
                raise HTTPException(status_code=400, detail="Dialogue session already ended.")

            participants = json.loads(convo.participants_json or "[]")
            npc_id = next((p for p in participants if p != "player"), None)
            sim_min = _get_sim_min(session)
            convo.ended_sim_min = sim_min

            transcript = json.loads(convo.transcript_json or "[]")
            summary = ""
            if npc_id and transcript:
                turns = len(transcript) // 2
                player_lines = [t["text"].strip() for t in transcript if t.get("speaker") == "player" and t.get("text")]
                topic_hint = "; ".join(line[:80] for line in player_lines[:2])
                summary = (
                    f"Had a {turns}-turn conversation with the player about: {topic_hint}."
                    if topic_hint
                    else f"Had a {turns}-turn conversation with the player."
                )
                convo.summary = summary
                MemoryStore().write(
                    session,
                    npc_id=npc_id,
                    text=summary,
                    sim_min=sim_min,
                    importance=compute_importance("dialogue_turn", involves_player=True),
                    people=[npc_id, "player"],
                    location_id=convo.place_id,
                )

            session.commit()
            return {"ok": True, "summary": summary}
