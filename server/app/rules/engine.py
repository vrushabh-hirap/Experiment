from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.models import NPCState, Relationship


def _clamp01(val: float) -> float:
    return round(max(0.0, min(1.0, val)), 4)


class RuleEngine:
    def update_relationship(
        self,
        session: Session,
        *,
        npc_id: str,
        other_id: str,
        sim_min: int,
        trust_delta: float = 0.0,
        affection_delta: float = 0.0,
        respect_delta: float = 0.0,
        familiarity_delta: float = 0.05,
        note: str | None = None,
    ) -> Relationship:
        rel = session.get(Relationship, (npc_id, other_id))
        if rel is None:
            rel = Relationship(
                npc_id=npc_id,
                other_id=other_id,
                trust=0.5,
                affection=0.5,
                respect=0.5,
                familiarity=0.0,
            )
            session.add(rel)

        rel.trust = _clamp01(float(rel.trust) + trust_delta)
        rel.affection = _clamp01(float(rel.affection) + affection_delta)
        rel.respect = _clamp01(float(rel.respect) + respect_delta)
        rel.familiarity = _clamp01(float(rel.familiarity) + familiarity_delta)
        if note:
            rel.notes = note
        rel.updated_sim_min = sim_min
        session.flush()
        return rel

    def update_mood(
        self,
        session: Session,
        *,
        state: NPCState,
        new_mood: str | None,
        intensity_delta: float = 0.0,
        sim_min: int,
    ) -> None:
        if new_mood and new_mood.strip():
            state.mood = new_mood.strip().lower()[:40]
        state.mood_intensity = _clamp01(float(state.mood_intensity) + intensity_delta)
        state.updated_sim_min = sim_min
        session.flush()
