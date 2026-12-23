from __future__ import annotations

import json
import re

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app.brain.loop import NPCBrain, Phase1WorldAdapter
from app.db.models import Conversation, NPC, NPCState, SimMeta
from app.db.session import get_db, get_write_lock
from app.llm.router import LLMRouter
from app.memory.importance import compute_importance
from app.memory.store import MemoryStore

router = APIRouter(prefix="/api/dialogue", tags=["dialogue"])
_world_adapter = Phase1WorldAdapter()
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

            return {
                "reply": out.reply,
                "action_taken": out.action_taken.model_dump() if out.action_taken else None,
                "speech": {"text": out.reply, "mood": out.mood},
                "provider": out.provider,
                "used_fallback": out.used_fallback,
            }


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
            if npc_id and transcript:
                summary = f"Had a {len(transcript)//2}-turn conversation with the player."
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
            return {"ok": True}
