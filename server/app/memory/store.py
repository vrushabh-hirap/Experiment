from __future__ import annotations

import json
from sqlalchemy.orm import Session

from app.db.models import Memory


def format_sim_time(sim_min: int) -> str:
    day = (sim_min // 1440) + 1
    rem = sim_min % 1440
    hour = rem // 60
    minute = rem % 60
    return f"Day {day}, {hour:02d}:{minute:02d}"


class MemoryStore:
    def write(
        self,
        session: Session,
        *,
        npc_id: str,
        text: str,
        sim_min: int,
        importance: float,
        mem_type: str = "episodic",
        people: list[str] | None = None,
        location_id: str | None = None,
        emotion: str = "neutral",
        source_type: str = "direct",
        source_npc_id: str | None = None,
        confidence: float = 1.0,
        event_id: int | None = None,
    ) -> Memory:
        mem = Memory(
            npc_id=npc_id,
            type=mem_type,
            sim_min=sim_min,
            sim_time_text=format_sim_time(sim_min),
            people_json=json.dumps(people or []),
            location_id=location_id,
            text=text.strip(),
            importance=max(0.0, min(1.0, float(importance))),
            emotion=emotion,
            source_type=source_type,
            source_npc_id=source_npc_id,
            confidence=confidence,
            last_accessed_sim_min=sim_min,
            access_count=0,
            event_id=event_id,
        )
        session.add(mem)
        session.flush()
        return mem
