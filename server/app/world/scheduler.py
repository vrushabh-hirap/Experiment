from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from sqlalchemy.orm import Session

from app.brain.loop import NPCBrain
from app.brain.world_adapter import DBWorldAdapter
from app.db.models import NPCState
from app.db.session import get_db, get_write_lock
from app.schemas.actions import ActionDecision
from app.world.state import world_service

logger = logging.getLogger(__name__)

TILE_SIZE = 32
DEFAULT_MOVE_SPEED_PX_PER_SEC = 82.0
BASE_ACTION_PAUSE_SEC = 0.45
RETRY_BACKOFF_SEC = 5.0
RETRY_BACKOFF_MAX_SEC = 10.0
MAX_RETRIES = 8


class ActionScheduler:
    """Minimal Phase 2 autonomous action-chain scheduler.

    When dialogue or a decision returns ``next_intent``, the follow-up think is
    scheduled after enough real time for the client to animate the action. This
    bridge lets Dr. Nora complete a multi-step task without manual think calls
    and will be superseded by the full Phase 3 SimEngine clock/timer loop.
    """

    def __init__(self, adapter: DBWorldAdapter | None = None) -> None:
        self.adapter = adapter or DBWorldAdapter()
        self.delay_scale: float = 1.0
        self.max_steps: int = 8
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._generations: dict[str, int] = {}

    def delay_for_action(self, action: ActionDecision, state: NPCState) -> float:
        if action.action == "move_to":
            distance = 0.0
            try:
                plan = json.loads(state.current_action_json or "{}")
                distance = float(plan.get("distance_tiles", 0.0) or 0.0)
            except (TypeError, ValueError, json.JSONDecodeError):
                distance = 0.0
            if distance > 0:
                seconds = (distance * TILE_SIZE) / DEFAULT_MOVE_SPEED_PX_PER_SEC
                return max(0.45, min(8.0, seconds))
            return 0.75
        if action.action == "wait":
            return 0.5
        return BASE_ACTION_PAUSE_SEC

    def cancel(self, npc_id: str) -> None:
        self._generations[npc_id] = self._generations.get(npc_id, 0) + 1
        task = self._tasks.pop(npc_id, None)
        if task is not None and not task.done():
            task.cancel()

    def cancel_all(self) -> None:
        for npc_id in list(self._tasks):
            self.cancel(npc_id)
        self._tasks.clear()

    def schedule(
        self,
        npc_id: str,
        *,
        delay_sec: float,
        router: Any,
    ) -> None:
        """Start (or replace) the continuation chain for an NPC."""
        self.cancel(npc_id)
        generation = self._generations[npc_id]
        task = asyncio.create_task(
            self._run_chain(npc_id, generation, max(0.0, delay_sec), router)
        )
        self._tasks[npc_id] = task
        task.add_done_callback(lambda t: self._on_done(npc_id, t))

    def _on_done(self, npc_id: str, task: asyncio.Task[None]) -> None:
        if self._tasks.get(npc_id) is task:
            self._tasks.pop(npc_id, None)
        if task.cancelled():
            return
        try:
            task.result()
        except Exception:
            # _run_chain logs its own errors; retrieve result to avoid warnings.
            pass

    async def _run_chain(
        self,
        npc_id: str,
        generation: int,
        initial_delay: float,
        router: Any,
    ) -> None:
        delay = initial_delay * self.delay_scale
        if delay > 0:
            await asyncio.sleep(delay)

        brain = NPCBrain(router, world_adapter=self.adapter)
        steps = 0
        retries = 0
        last_observation = ""
        while steps < self.max_steps:
            if self._generations.get(npc_id) != generation:
                return
            action: ActionDecision | None = None
            next_delay = BASE_ACTION_PAUSE_SEC
            retry_needed = False
            replan_observation: str | None = None
            try:
                async with get_write_lock():
                    with get_db() as session:
                        state = session.get(NPCState, npc_id)
                        if state is None or not (state.current_intent or "").strip():
                            return
                        sim_min = world_service.advance_sim_min(session, 1)
                        intent = state.current_intent
                        out = await brain.think(
                            session,
                            npc_id=npc_id,
                            sim_min=sim_min,
                            trigger=f"Continue current intent: {intent}",
                            observation=(
                                f"{last_observation} (ongoing intent: {intent})"
                                if last_observation
                                else f"Continuing task: {intent}"
                            ),
                        )
                        action = out.decision
                        session.commit()
                        next_delay = self.delay_for_action(action, state)
                        retry_needed = bool(
                            out.used_fallback
                            and (state.current_intent or "").strip()
                        )
                        if retry_needed:
                            replan_observation = out.observation
                await self.adapter.flush_broadcasts()
            except asyncio.CancelledError:
                self.adapter.discard_pending_broadcasts()
                raise
            except Exception:
                self.adapter.discard_pending_broadcasts()
                logger.exception("Autonomous action chain failed for NPC %s", npc_id)
                return

            if retry_needed:
                last_observation = replan_observation or last_observation
                retries += 1
                if retries > MAX_RETRIES:
                    # Never strand an NPC behind a stale intent after the retry
                    # budget is spent; schedules/needs must resume.
                    async with get_write_lock():
                        with get_db() as session:
                            state = session.get(NPCState, npc_id)
                            if state is not None and self._generations.get(npc_id) == generation:
                                state.current_intent = None
                                session.commit()
                    return
                delay = min(RETRY_BACKOFF_MAX_SEC, RETRY_BACKOFF_SEC * retries) * self.delay_scale
                if delay > 0:
                    await asyncio.sleep(delay)
                continue

            # A valid step completed; later transient failures get a fresh retry budget.
            retries = 0
            last_observation = ""
            steps += 1
            if not (action.next_intent and action.next_intent.strip()):
                return
            delay = max(0.0, next_delay * self.delay_scale)
            if delay > 0:
                await asyncio.sleep(delay)


action_scheduler = ActionScheduler()
