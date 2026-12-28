from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any, Callable

from sqlalchemy import select
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from app.brain.loop import NPCBrain
from app.brain.world_adapter import DBWorldAdapter
from app.config import get_settings
from app.db.models import NPCState, SimMeta
from app.db.session import get_db, get_engine, get_write_lock
from app.llm.router import LLMRouter
from app.sim.engine import SimEngine, SimStepSummary, sim_engine
from app.sim.recovery import RecoveryReport, checkpoint_wal, recover_on_startup
from app.world.events import event_bus

logger = logging.getLogger(__name__)


class SimRuntime:
    """Background real-time simulation tick loop with offline catch-up.

    Every ~0.5s it converts real elapsed time into sim minutes using the persisted
    clock speed/pause state, advances schedules/needs, drains triggered thinks, and
    broadcasts WS clock/npc events after the DB transaction commits.
    """

    def __init__(
        self,
        engine: SimEngine | None = None,
        *,
        router_factory: Callable[[], LLMRouter] | None = None,
    ) -> None:
        self.engine = engine or sim_engine
        self.router_factory = router_factory or LLMRouter
        self._router: LLMRouter | None = None
        self._task: asyncio.Task[None] | None = None
        self._followup_tasks: set[asyncio.Task[Any]] = set()
        self._last_clock_emit_monotonic: float = 0.0
        self._last_clock_emit_sim_min: int | None = None
        self._last_clock_emit_paused: bool | None = None
        self.last_recovery: RecoveryReport | None = None

    def _get_router(self) -> LLMRouter:
        if self._router is None:
            self._router = self.router_factory()
        return self._router

    def _sim_cfg(self) -> dict[str, Any]:
        return get_settings().simulation_config.get("clock", {}) or {}

    @staticmethod
    def is_enabled() -> bool:
        return bool(getattr(get_settings(), "mohalla_sim_loop", True))

    async def start(self) -> None:
        if not self.is_enabled() or self._task is not None:
            return
        try:
            await self._offline_catchup()
        except Exception:
            logger.exception("Offline simulation catch-up failed; continuing with live loop")
        self._task = asyncio.create_task(self._run_loop(), name="mohalla-sim-loop")

    async def stop(self) -> None:
        for task in list(self._followup_tasks):
            task.cancel()
        self._followup_tasks.clear()

        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("Simulation loop shutdown error")

        if self.is_enabled():
            try:
                async with get_write_lock():
                    with get_db() as session:
                        self.engine.clock.heartbeat(session, time.time())
                        session.commit()
                checkpoint_wal(get_engine())
            except Exception:
                pass

    async def _offline_catchup(self) -> None:
        now_ts = time.time()
        max_offline_min = int(self._sim_cfg().get("max_offline_sim_min", 4320))
        clock = self.engine.clock
        async with get_write_lock():
            try:
                with get_db() as session:
                    if session.get(SimMeta, "sim_min") is None:
                        return
                    state = clock.get_state(session)
                    # Reconcile expired reservations, in-flight actions & orphaned intents.
                    self.last_recovery = recover_on_startup(session, sim_min=int(state["sim_min"]))
                    try:
                        self._get_router().hydrate_from_db(session)
                    except Exception:
                        pass
                    last_row = session.get(SimMeta, "last_wall_time")
                    if state["paused"] or last_row is None or last_row.value is None:
                        clock.heartbeat(session, now_ts)
                        session.commit()
                        return
                    try:
                        last_ts = float(last_row.value)
                    except (TypeError, ValueError):
                        last_ts = now_ts
                    gap_sec = max(0.0, now_ts - last_ts)
                    delta_raw = int(math.floor(gap_sec * float(state["speed"])))
                    delta = max(0, min(delta_raw, max_offline_min))
                    if delta <= 0:
                        clock.heartbeat(session, now_ts)
                        session.commit()
                        return
                    brain = NPCBrain(self._get_router(), world_adapter=DBWorldAdapter())
                    summary = await self.engine.step_minutes(
                        session,
                        delta_min=delta,
                        brain=brain,
                        tick_size_min=30,
                        mode="offline",
                        offline=True,
                        broadcast=False,
                    )
                    clock.heartbeat(session, now_ts)
                    # Offline catch-up resolves whole minutes; drop any sub-minute remainder.
                    frac_row = session.get(SimMeta, "sim_frac")
                    if frac_row is not None:
                        frac_row.value = "0"
                    session.commit()
                    logger.info(
                        "Offline catch-up advanced %s sim-min (real gap %.1fs, capped at %s): "
                        "transitions=%s plans=%s offline_thinks=%s",
                        delta,
                        gap_sec,
                        max_offline_min,
                        summary.tier0_transitions,
                        summary.daily_plans_created,
                        summary.offline_thinks_run,
                    )
            except (OperationalError, SQLAlchemyError):
                logger.debug("Offline catch-up skipped (schema not ready)", exc_info=True)

    async def _run_loop(self) -> None:
        interval = max(0.1, float(self._sim_cfg().get("tick_interval_sec", 0.5)))
        while True:
            await asyncio.sleep(interval)
            try:
                await self.tick_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Simulation tick failed")

    async def tick_once(self, now_ts: float | None = None) -> SimStepSummary | None:
        """Advance one realtime tick: clock -> schedules/needs/thinks -> commit -> broadcast."""
        now_ts = time.time() if now_ts is None else float(now_ts)
        clock = self.engine.clock
        summary: SimStepSummary | None = None
        clock_state: dict[str, Any] | None = None
        broadcasts: list[tuple[str, dict[str, Any]]] = []
        followups: list[dict[str, Any]] = []

        async with get_write_lock():
            try:
                with get_db() as session:
                    if session.get(SimMeta, "sim_min") is None:
                        return None
                    delta = clock.consume_elapsed(session, now_ts)
                    if delta <= 0:
                        session.commit()
                        return None
                    brain = NPCBrain(self._get_router(), world_adapter=DBWorldAdapter())
                    summary = await self.engine.process_live_tick(
                        session,
                        sim_min=clock.get_sim_min(session),
                        delta_min=delta,
                        brain=brain,
                        tick_size_min=30,
                        broadcast=True,
                    )
                    session.commit()
                    clock_state = clock.get_state(session)
                    broadcasts = list(summary.broadcasts)
                    followups = list(summary.followups)
            except (OperationalError, SQLAlchemyError):
                logger.debug("Simulation tick skipped (schema not ready)", exc_info=True)
                return None

        # Publish only after the transaction committed.
        for msg_type, payload in broadcasts:
            await event_bus.publish(msg_type, payload)
        for followup in followups:
            self._schedule_followup(followup)
        if clock_state is not None and self._should_emit_clock(clock_state):
            await event_bus.publish("clock", clock_state)
        return summary

    def _should_emit_clock(self, clock_state: dict[str, Any]) -> bool:
        now = time.monotonic()
        sim_min = int(clock_state.get("sim_min", 0))
        paused = bool(clock_state.get("paused", False))
        changed = (
            self._last_clock_emit_sim_min is None
            or (sim_min - self._last_clock_emit_sim_min) >= 10
            or paused != self._last_clock_emit_paused
        )
        elapsed = now - self._last_clock_emit_monotonic
        if changed or elapsed >= 2.0:
            self._last_clock_emit_sim_min = sim_min
            self._last_clock_emit_paused = paused
            self._last_clock_emit_monotonic = now
            return True
        return False

    def schedule_followup(self, followup: dict[str, Any]) -> None:
        """Schedule a delayed follow-up think from REST/dialogue flows."""
        self._schedule_followup(followup)

    def _schedule_followup(self, followup: dict[str, Any]) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._delayed_enqueue(followup))
        self._followup_tasks.add(task)

        def _done(t: asyncio.Task[Any]) -> None:
            self._followup_tasks.discard(t)
            if not t.cancelled():
                try:
                    t.result()
                except Exception:
                    logger.exception("Delayed follow-up think failed")

        task.add_done_callback(_done)

    async def _delayed_enqueue(self, followup: dict[str, Any]) -> None:
        delay = max(0.0, float(followup.get("delay_sec", 0.5)))
        if delay > 0:
            await asyncio.sleep(delay)
        self.engine.scheduler.enqueue(
            npc_id=str(followup["npc_id"]),
            trigger=str(followup.get("trigger", "meaningful_completion")),
            observation=str(followup.get("observation", "")),
            priority=int(followup.get("priority", 5)),
        )


sim_runtime = SimRuntime()
