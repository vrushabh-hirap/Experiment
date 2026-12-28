from __future__ import annotations

import asyncio
from typing import Any

from sqlalchemy.orm import Session

from app.actions.executor import ActionExecutor
from app.actions.validator import WorldViewForValidation
from app.db.models import NPC, NPCState
from app.schemas.actions import ActionDecision
from app.world.state import WorldService, world_service


class DBWorldAdapter:
    """Phase 2 SQLite-backed world adapter matching NPCBrain's adapter interface."""

    def __init__(self, service: WorldService | None = None) -> None:
        self.service = service or world_service
        self.executor = ActionExecutor(self.service)
        # Broadcasts are scoped per asyncio task so concurrent dialogue requests
        # and autonomous action chains cannot leak broadcasts into each other.
        self._pending_by_task: dict[Any, list[tuple[str, dict]]] = {}
        # Outcome of the most recent execute_action call in this adapter.
        self.last_execution_ok: bool = True

    def _task_key(self) -> Any:
        try:
            return asyncio.current_task()
        except RuntimeError:
            return None

    def build_validation_view(
        self,
        session: Session,
        npc_id: str,
        state: NPCState,
    ) -> WorldViewForValidation:
        return self.service.build_validation_view(session, npc_id, state)

    def get_objects(self, session: Session) -> dict[str, dict]:
        """DB-backed objects for context building (id -> object dict)."""
        return self.service.get_objects_dict(session)

    def derive_continuation_intent(
        self,
        session: Session,
        *,
        state: NPCState,
        action: str,
        object_id: str | None = None,
    ) -> str | None:
        return self.service.derive_continuation_intent(
            session,
            state=state,
            action=action,
            object_id=object_id,
        )

    def execute_action(
        self,
        session: Session,
        npc: NPC,
        state: NPCState,
        decision: ActionDecision,
        sim_min: int,
    ) -> str:
        outcome = self.executor.execute(
            session,
            npc=npc,
            state=state,
            decision=decision,
            sim_min=sim_min,
        )
        self.last_execution_ok = bool(outcome.ok)
        key = self._task_key()
        self._pending_by_task.setdefault(key, []).extend(outcome.broadcasts)
        return outcome.observation

    def take_pending_broadcasts(self) -> list[tuple[str, dict]]:
        key = self._task_key()
        return self._pending_by_task.pop(key, [])

    async def flush_broadcasts(self) -> None:
        for msg_type, payload in self.take_pending_broadcasts():
            await self.service.bus.publish(msg_type, payload)

    def discard_pending_broadcasts(self) -> None:
        self._pending_by_task.pop(self._task_key(), None)
