from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Schedule

ACTIVITY_LABELS: dict[str, str] = {
    "work": "Working",
    "eat": "Eating",
    "sleep": "Sleeping",
    "socialise": "Socialising",
    "free": "Relaxing",
    "walking": "Walking",
    "working": "Working",
    "idle": "Looking around",
}


def describe_activity(activity: str, place_name: str | None = None) -> str:
    """Human-readable activity label for snapshots, WS events, and the HUD."""
    key = (activity or "idle").strip().lower()
    base = ACTIVITY_LABELS.get(key, key.replace("_", " ").capitalize() or "Looking around")
    if place_name:
        return f"{base} at {place_name}"
    return base


def get_active_schedule(session: Session, npc_id: str, sim_min: int) -> Schedule | None:
    minute_of_day = sim_min % 1440
    entries = list(session.scalars(select(Schedule).where(Schedule.npc_id == npc_id)))
    matches = [e for e in entries if e.start_min <= minute_of_day < e.end_min]
    if not matches:
        return None
    matches.sort(key=lambda e: e.priority, reverse=True)
    return matches[0]


def next_schedule_boundary(session: Session, npc_id: str, sim_min: int) -> int | None:
    minute_of_day = sim_min % 1440
    day_base = (sim_min // 1440) * 1440
    entries = list(session.scalars(select(Schedule).where(Schedule.npc_id == npc_id)))
    if not entries:
        return None
    boundaries = sorted({b for e in entries for b in (e.start_min, e.end_min) if b > minute_of_day})
    if boundaries:
        return day_base + boundaries[0]
    return day_base + 1440 + min(e.start_min for e in entries)
