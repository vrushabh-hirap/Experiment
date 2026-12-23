"""Seed database with initial places, NPCs, state, and starter memories."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import SERVER_ROOT, get_settings
from app.db.fts import ensure_fts
from app.db.models import Base, Memory, NPC, NPCState, Place, SimMeta
from app.db.session import get_db, get_engine

SEEDS_DIR = SERVER_ROOT / "seeds"


def seed_session(session: Session) -> None:
    places_file = SEEDS_DIR / "places.yaml"
    if places_file.exists():
        data = yaml.safe_load(places_file.read_text(encoding="utf-8")) or {}
        for p in data.get("places", []):
            if session.get(Place, p["id"]) is None:
                session.add(
                    Place(
                        id=p["id"],
                        name=p["name"],
                        type=p.get("type"),
                        parent_id=p.get("parent_id"),
                        rect_json=json.dumps(p.get("rect")) if p.get("rect") else None,
                        properties_json=json.dumps(p.get("properties", {})),
                    )
                )
        session.flush()

    cast_file = SEEDS_DIR / "cast.json"
    if cast_file.exists():
        cast = json.loads(cast_file.read_text(encoding="utf-8"))
        for npc_data in cast.get("npcs", []):
            if session.get(NPC, npc_data["id"]) is None:
                session.add(
                    NPC(
                        id=npc_data["id"],
                        name=npc_data["name"],
                        profession=npc_data["profession"],
                        age=npc_data.get("age"),
                        background=npc_data.get("background"),
                        traits_json=json.dumps(npc_data["traits"]),
                        values_json=json.dumps(npc_data["values"]),
                        fears_json=json.dumps(npc_data["fears"]),
                        speech_style=npc_data.get("speech_style"),
                        long_term_goals_json=json.dumps(npc_data["long_term_goals"]),
                        home_place_id=npc_data.get("home_place_id"),
                        work_place_id=npc_data.get("work_place_id"),
                        baseline_mood=npc_data.get("baseline_mood", "neutral"),
                    )
                )
                session.flush()

            if session.get(NPCState, npc_data["id"]) is None:
                st = npc_data.get("initial_state", {})
                session.add(
                    NPCState(
                        npc_id=npc_data["id"],
                        place_id=st.get("place_id"),
                        tile_x=st.get("tile_x", 0),
                        tile_y=st.get("tile_y", 0),
                        facing=st.get("facing", "south"),
                        activity=st.get("activity", "idle"),
                        current_goal=st.get("current_goal"),
                        mood=st.get("mood", "neutral"),
                        mood_intensity=st.get("mood_intensity", 0.5),
                        needs_json=json.dumps(st.get("needs", {})),
                        inventory_json=json.dumps(st.get("inventory", {})),
                        is_sleeping=0,
                        updated_sim_min=540,
                    )
                )
                for mem in npc_data.get("initial_memories", []):
                    session.add(
                        Memory(
                            npc_id=npc_data["id"],
                            type=mem["type"],
                            sim_min=mem["sim_min"],
                            sim_time_text=mem["sim_time_text"],
                            people_json=json.dumps(mem.get("people", [])),
                            location_id=mem.get("location_id"),
                            text=mem["text"],
                            importance=mem["importance"],
                            emotion=mem.get("emotion", "neutral"),
                            source_type="direct",
                            confidence=1.0,
                            last_accessed_sim_min=mem["sim_min"],
                        )
                    )

    defaults = {
        "sim_min": "540",
        "sim_speed": "10.0",
        "paused": "false",
        "world_version": "1",
    }
    for k, v in defaults.items():
        if session.get(SimMeta, k) is None:
            session.add(SimMeta(key=k, value=v))

    session.commit()


def main() -> None:
    settings = get_settings()
    engine = get_engine()
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    with get_db() as session:
        seed_session(session)
    print(f"Seeded database at {settings.db_file}")


if __name__ == "__main__":
    main()
