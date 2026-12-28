from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.db.models import NPCState, WorldObject
from app.world.events import EventBus


@dataclass
class RecoveryReport:
    sim_min: int
    expired_reservations_cleared: int = 0
    inflight_actions_resolved: int = 0
    orphaned_intents_cleared: int = 0
    details: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sim_min": self.sim_min,
            "expired_reservations_cleared": self.expired_reservations_cleared,
            "inflight_actions_resolved": self.inflight_actions_resolved,
            "orphaned_intents_cleared": self.orphaned_intents_cleared,
            "details": list(self.details),
        }


def recover_on_startup(session: Session, *, sim_min: int) -> RecoveryReport:
    """Reconcile expired reservations, in-flight actions, and orphaned intents."""
    report = RecoveryReport(sim_min=int(sim_min))

    # 1. Clear expired world_object reservations (keep active future claims).
    for obj in session.scalars(select(WorldObject).where(WorldObject.reserved_by.is_not(None))):
        until = obj.reserved_until_sim_min
        if until is None or int(until) <= int(sim_min):
            prev_owner = obj.reserved_by
            obj.reserved_by = None
            obj.reserved_until_sim_min = None
            report.expired_reservations_cleared += 1
            msg = f"Cleared expired reservation on {obj.id} (was {prev_owner})."
            report.details.append(msg)
            EventBus.record_event(
                session,
                sim_min=sim_min,
                event_type="reservation_expired",
                actors=[prev_owner] if prev_owner else [],
                place_id=obj.place_id,
                description=msg,
                importance=0.2,
            )

    # 2. Resolve in-flight move_to plans & clear orphaned intents.
    for st in session.scalars(select(NPCState)):
        if (st.current_intent or "").strip():
            st.current_intent = None
            report.orphaned_intents_cleared += 1

        if st.current_action_json:
            try:
                plan = json.loads(st.current_action_json)
            except (TypeError, ValueError, json.JSONDecodeError):
                plan = {}
            if isinstance(plan, dict) and "tile_x" in plan and "tile_y" in plan:
                st.tile_x = int(plan["tile_x"])
                st.tile_y = int(plan["tile_y"])
                if plan.get("place_id"):
                    st.place_id = str(plan["place_id"])
            st.current_action_json = None
            if st.activity == "walking":
                st.activity = "idle"
            report.inflight_actions_resolved += 1
            report.details.append(f"Resolved in-flight action for {st.npc_id}.")

    if (
        report.expired_reservations_cleared > 0
        or report.inflight_actions_resolved > 0
        or report.orphaned_intents_cleared > 0
    ):
        EventBus.record_event(
            session,
            sim_min=sim_min,
            event_type="server_recovered",
            description=(
                f"Startup recovery: {report.expired_reservations_cleared} reservation(s) expired, "
                f"{report.inflight_actions_resolved} action(s) resolved, "
                f"{report.orphaned_intents_cleared} orphaned intent(s) cleared."
            ),
            payload=report.as_dict(),
            importance=0.35,
        )

    session.flush()
    return report


def checkpoint_wal(engine: Engine) -> bool:
    """Safely truncate SQLite WAL so file copies/backups are consistent."""
    try:
        with engine.begin() as conn:
            conn.execute(text("PRAGMA wal_checkpoint(TRUNCATE);"))
        return True
    except Exception:
        return False
