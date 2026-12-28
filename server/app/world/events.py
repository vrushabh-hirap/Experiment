from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import Event
from app.memory.store import format_sim_time

WSListener = Callable[[dict[str, Any]], Awaitable[None]]


def make_envelope(msg_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "v": 1,
        "type": msg_type,
        "ts": int(time.time()),
        "payload": payload,
    }


class EventBus:
    """In-process async event hub feeding /ws/world and perception listeners."""

    def __init__(self) -> None:
        self._listeners: list[WSListener] = []
        self._lock = asyncio.Lock()

    def subscribe(self, listener: WSListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener: WSListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    async def publish(self, msg_type: str, payload: dict[str, Any]) -> None:
        envelope = make_envelope(msg_type, payload)
        async with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                await listener(envelope)
            except Exception:
                # Never let a disconnected WS client break world simulation
                pass

    @staticmethod
    def record_event(
        session: Session,
        *,
        sim_min: int,
        event_type: str,
        actors: list[str] | None = None,
        place_id: str | None = None,
        description: str = "",
        payload: dict[str, Any] | None = None,
        result: str = "success",
        importance: float = 0.4,
        run_id: str | None = None,
        caused_by_event_id: int | None = None,
    ) -> Event:
        ev = Event(
            run_id=run_id,
            sim_min=sim_min,
            sim_time_text=format_sim_time(sim_min),
            type=event_type,
            actors_json=json.dumps(actors or []),
            place_id=place_id,
            description=description,
            payload_json=json.dumps(payload or {}),
            result=result,
            importance=importance,
            caused_by_event_id=caused_by_event_id,
        )
        session.add(ev)
        session.flush()
        return ev


event_bus = EventBus()
