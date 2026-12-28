from __future__ import annotations

import time
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import SimMeta
from app.memory.store import format_sim_time


def _set_meta(session: Session, key: str, value: str) -> None:
    row = session.get(SimMeta, key)
    if row is None:
        session.add(SimMeta(key=key, value=value))
    else:
        row.value = value


def _get_meta(session: Session, key: str, default: str) -> str:
    row = session.get(SimMeta, key)
    return row.value if row and row.value is not None else default


class SimClock:
    """Authoritative simulation clock persisted in sim_meta."""

    def get_state(self, session: Session) -> dict[str, Any]:
        sim_min = int(_get_meta(session, "sim_min", "540"))
        speed = float(_get_meta(session, "sim_speed", "10.0"))
        paused = _get_meta(session, "paused", "false").lower() == "true"
        return {
            "sim_min": sim_min,
            "sim_time_text": format_sim_time(sim_min),
            "speed": speed,
            "paused": paused,
        }

    def get_sim_min(self, session: Session) -> int:
        return int(_get_meta(session, "sim_min", "540"))

    def set_sim_min(self, session: Session, sim_min: int) -> int:
        clamped = max(0, int(sim_min))
        _set_meta(session, "sim_min", str(clamped))
        _set_meta(session, "last_wall_time", str(time.time()))
        session.flush()
        return clamped

    def advance(self, session: Session, delta_min: int) -> int:
        cur = self.get_sim_min(session)
        return self.set_sim_min(session, cur + max(0, int(delta_min)))

    def heartbeat(self, session: Session, now: float | None = None) -> None:
        """Persist the wall-clock anchor without changing sim_min."""
        _set_meta(session, "last_wall_time", str(time.time() if now is None else now))
        session.flush()

    def consume_elapsed(self, session: Session, now: float | None = None) -> int:
        """Convert real elapsed time since last_wall_time into whole sim minutes.

        Handles pause and sub-minute fractions (persisted in sim_meta/sim_frac) so
        repeated 0.5s ticks never lose or double-count time. Updates the heartbeat
        anchor on every call.
        """
        now_ts = time.time() if now is None else float(now)
        state = self.get_state(session)
        raw_last = _get_meta(session, "last_wall_time", str(now_ts))
        try:
            last_ts = float(raw_last)
        except (TypeError, ValueError):
            last_ts = now_ts
        elapsed_sec = max(0.0, now_ts - last_ts)
        _set_meta(session, "last_wall_time", str(now_ts))

        if state["paused"]:
            session.flush()
            return 0

        try:
            frac = float(_get_meta(session, "sim_frac", "0"))
        except (TypeError, ValueError):
            frac = 0.0
        total = elapsed_sec * float(state["speed"]) + max(0.0, frac)
        whole = int(total)
        frac = total - whole
        _set_meta(session, "sim_frac", f"{frac:.6f}")
        if whole > 0:
            sim_min = self.get_sim_min(session) + whole
            _set_meta(session, "sim_min", str(sim_min))
        session.flush()
        return whole

    def set_control(
        self,
        session: Session,
        *,
        paused: bool | None = None,
        speed: float | None = None,
    ) -> dict[str, Any]:
        if paused is not None:
            _set_meta(session, "paused", "true" if paused else "false")
        if speed is not None:
            _set_meta(session, "sim_speed", str(max(0.1, min(3600.0, float(speed)))))
        _set_meta(session, "last_wall_time", str(time.time()))
        session.flush()
        return self.get_state(session)
