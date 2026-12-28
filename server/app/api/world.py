from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from app.actions.registry import get_allowed_actions
from app.brain.context_builder import ContextBuilder, format_known_object_lines
from app.db.models import NPC, NPCState, Place, Relationship
from app.db.session import get_db
from app.memory.retrieval import MemoryRetriever
from app.memory.store import format_sim_time
from app.world.state import world_service

router = APIRouter(prefix="/api", tags=["world"])


@router.get("/world/snapshot")
def get_world_snapshot() -> dict:
    with get_db() as session:
        return world_service.get_snapshot(session)


@router.get("/npcs/{npc_id}")
def get_npc_detail(npc_id: str) -> dict:
    with get_db() as session:
        detail = world_service.get_npc_detail(session, npc_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"NPC '{npc_id}' not found.")
        return detail


@router.get("/npcs/{npc_id}/memories")
def search_npc_memories(npc_id: str, q: str = Query(default=""), k: int = Query(default=6, ge=1, le=20)) -> dict:
    with get_db() as session:
        if session.get(NPC, npc_id) is None:
            raise HTTPException(status_code=404, detail=f"NPC '{npc_id}' not found.")
        sim_min = world_service.get_sim_min(session)
        hits = MemoryRetriever().search(
            session,
            npc_id=npc_id,
            query_text=q,
            current_sim_min=sim_min,
            people=[npc_id],
            k=k,
            update_access=False,
        )
        return {
            "npc_id": npc_id,
            "query": q,
            "memories": [
                {
                    "id": h.memory.id,
                    "score": h.score,
                    "sim_time_text": h.memory.sim_time_text,
                    "text": h.memory.text,
                    "importance": h.memory.importance,
                    "emotion": h.memory.emotion,
                }
                for h in hits
            ],
        }


@router.get("/npcs/{npc_id}/prompt-preview")
def get_prompt_preview(npc_id: str, trigger: str = Query(default="check clinic")) -> dict:
    with get_db() as session:
        npc = session.get(NPC, npc_id)
        state = session.get(NPCState, npc_id)
        if npc is None or state is None:
            raise HTTPException(status_code=404, detail=f"NPC '{npc_id}' not found.")
        sim_min = world_service.get_sim_min(session)
        place = session.get(Place, state.place_id) if state.place_id else None
        inv = json.loads(state.inventory_json or "{}")
        allowed = get_allowed_actions(
            in_dialogue=False,
            has_inventory=any(v > 0 for v in inv.values()),
            has_objects_nearby=True,
        )
        mems = MemoryRetriever().search(
            session,
            npc_id=npc_id,
            query_text=f"{trigger} {state.current_goal or ''}",
            current_sim_min=sim_min,
            people=[npc_id],
            k=6,
            update_access=False,
        )
        rels = list(session.scalars(select(Relationship).where(Relationship.npc_id == npc_id)))
        objects = world_service.get_objects_dict(session)
        nearby_objs = [
            f"{oid} ({o.get('name', oid)})"
            for oid, o in objects.items()
            if o.get("place_id") == state.place_id
        ]
        known_objects = format_known_object_lines(objects)
        known_places = [
            f"{p.id} ({p.name})"
            for p in session.scalars(select(Place))
        ]
        from app.communication.bundle import services_for_session

        services = services_for_session(session)
        beliefs = services.knowledge.belief_lines(session, npc_id, limit=8)
        promises = services.promises.prompt_lines(session, npc_id)
        built = ContextBuilder().build_decision_prompt(
            npc=npc,
            state=state,
            sim_time_text=format_sim_time(sim_min),
            location_name=place.name if place else (state.place_id or "Unknown"),
            nearby_people=["player"],
            nearby_objects=nearby_objs,
            observation=trigger,
            memories=mems,
            relationships=rels,
            allowed_actions=allowed,
            known_places=known_places,
            known_objects=known_objects,
            beliefs=beliefs,
            promises=promises,
        )
        return {
            "npc_id": npc_id,
            "prompt_version": built.prompt_version,
            "estimated_tokens": built.estimated_tokens,
            "system_message": built.system_message,
            "user_message": built.user_message,
        }
