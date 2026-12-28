from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.brain.loop import NPCBrain
from app.brain.scheduler import ThinkScheduler
from app.brain.triggers import (
    PRIORITY_HIGH,
    PRIORITY_NORMAL,
    get_trigger_policy,
)
from app.communication.bundle import CommServices, set_session_services
from app.communication.config import CommConfig
from app.communication.conversation import ConversationEngine
from app.db.models import NPC, NPCState, Place, Schedule, SimMeta, WorldObject
from app.memory.importance import compute_importance
from app.memory.store import MemoryStore, format_sim_time
from app.rules.needs import NeedsEngine
from app.sim.clock import SimClock
from app.sim.schedules import describe_activity, get_active_schedule
from app.world.events import EventBus
from app.world.state import WorldService, world_service

# Which schedule activity satisfies a given urgent need.
NEED_TO_ACTIVITY = {
    "energy": "sleep",
    "hunger": "eat",
    "social": "socialise",
}

NEED_GOALS = {
    "energy": "rest at home to recover energy",
    "hunger": "eat a meal to recover hunger",
    "social": "chat with a neighbour",
}

# After a task/action completes away from the scheduled place, give the NPC a
# short sim-time grace window before the schedule pulls them back. Prevents a
# just-completed player/dialogue task from being yanked away on the next tick.
SCHEDULE_RESUME_GRACE_MIN = 30


def _meta_get(session: Session, key: str, default: str = "") -> str:
    row = session.get(SimMeta, key)
    return row.value if row is not None and row.value is not None else default


def _meta_set(session: Session, key: str, value: str) -> None:
    row = session.get(SimMeta, key)
    if row is None:
        session.add(SimMeta(key=key, value=value))
    else:
        row.value = value


class DailyPlan(BaseModel):
    priorities: list[str] = Field(default_factory=list, max_length=5)
    summary: str = Field(default="Keep up with daily responsibilities.", max_length=200)


@dataclass
class SimStepSummary:
    sim_min_start: int
    sim_min_end: int
    tier0_transitions: int = 0
    daily_plans_created: int = 0
    llm_thinks_run: int = 0
    retries_guarded: int = 0
    events_emitted: list[str] = field(default_factory=list)
    broadcasts: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    followups: list[dict[str, Any]] = field(default_factory=list)
    offline_thinks_run: int = 0


class SimEngine:
    """Headless simulation engine driving clock, schedules, needs, triggers, and replanning."""

    def __init__(
        self,
        *,
        world: WorldService | None = None,
        clock: SimClock | None = None,
        needs: NeedsEngine | None = None,
        scheduler: ThinkScheduler | None = None,
        memory_store: MemoryStore | None = None,
        max_consecutive_failures: int = 2,
        comm_config: CommConfig | dict[str, Any] | None = None,
    ) -> None:
        self.world = world or world_service
        self.clock = clock or SimClock()
        self.needs = needs or NeedsEngine()
        self.scheduler = scheduler or ThinkScheduler()
        self.memory_store = memory_store or MemoryStore()
        self.max_consecutive_failures = max_consecutive_failures
        if isinstance(comm_config, CommConfig):
            self.comm_config = comm_config
        elif isinstance(comm_config, dict):
            self.comm_config = CommConfig.from_settings(comm_config)
        else:
            self.comm_config = CommConfig.from_settings()
        self.comm_services = CommServices.from_config(self.comm_config)
        self.conversation = ConversationEngine(
            config=self.comm_config,
            knowledge=self.comm_services.knowledge,
            promises=self.comm_services.promises,
            memory_store=self.memory_store,
        )
        self._last_planned_day: dict[str, int] = {}
        self._last_consolidated_day: dict[str, int] = {}
        self._consecutive_failures: dict[str, int] = {}
        self._last_schedule_key: dict[str, tuple[Any, ...]] = {}
        self._need_override: dict[str, str] = {}
        self._followup_count: dict[str, int] = {}
        self._followup_sim_min: dict[str, int] = {}

    # ------------------------------------------------------------------ events
    def inject_event(
        self,
        session: Session,
        *,
        event_type: str,
        payload: dict[str, Any],
        place_id: str | None = None,
        sim_min: int | None = None,
    ) -> int:
        now = sim_min if sim_min is not None else self.clock.get_sim_min(session)
        desc = payload.get("description")
        set_session_services(session, self.comm_services)

        target_obj_id = payload.get("object_id")
        target_obj: WorldObject | None = None
        if target_obj_id:
            target_obj = session.get(WorldObject, target_obj_id)
            if target_obj is not None:
                st = json.loads(target_obj.state_json or "{}")
                if event_type == "object_broken":
                    st["working"] = False
                elif event_type == "object_fixed":
                    st["working"] = True
                    st["repaired_at_sim_min"] = now
                elif event_type == "low_stock":
                    stock = dict(st.get("stock", {}))
                    item = payload.get("item", "fever_medicine")
                    stock[item] = int(payload.get("quantity", 0))
                    st["stock"] = stock
                target_obj.state_json = json.dumps(st)
                place_id = place_id or target_obj.place_id

        if not desc:
            if event_type == "low_stock" and target_obj is not None:
                item = payload.get("item", "fever_medicine")
                qty = int(payload.get("quantity", 0))
                desc = (
                    f"Low stock reported: {target_obj.name} has only {qty} {item} left. "
                    "Restock it by ordering supplies at the market_counter "
                    "(use_object market_counter with use='order_stock')."
                )
            elif event_type == "object_broken" and target_obj is not None:
                desc = (
                    f"Broken equipment reported: {target_obj.name} is not working. "
                    "Bring a wrench and use_object with use='repair' on it."
                )
            else:
                desc = f"Injected event: {event_type}"

        ev = EventBus.record_event(
            session,
            sim_min=now,
            event_type=event_type,
            place_id=place_id,
            description=desc,
            payload=payload,
            importance=0.75,
        )

        # Wake NPCs who are at the place or own the affected object.
        for st in session.scalars(select(NPCState)):
            owns_obj = False
            if target_obj is not None:
                owns_obj = target_obj.owner_npc_id == st.npc_id
            if owns_obj or (place_id and st.place_id == place_id):
                self.scheduler.enqueue(
                    npc_id=st.npc_id,
                    trigger="world_event",
                    observation=desc,
                    priority=PRIORITY_HIGH,
                )
                # Direct observation for the owner and anyone present at the place.
                if event_type == "object_broken" and target_obj is not None:
                    self.comm_services.knowledge.observe(
                        session,
                        npc_id=st.npc_id,
                        fact_key=f"machine:{target_obj.id}:broken",
                        sim_min=now,
                        description=f"The {target_obj.name} is broken and needs repair.",
                        event_id=ev.id,
                    )
        session.flush()
        return ev.id

    # ------------------------------------------------------------------- clock
    async def step_minutes(
        self,
        session: Session,
        *,
        delta_min: int,
        brain: NPCBrain | None = None,
        npc_ids: list[str] | None = None,
        tick_size_min: int = 30,
        mode: str = "jump",
        broadcast: bool = False,
        offline: bool = False,
    ) -> SimStepSummary:
        """Advance the persisted clock and process each chunk.

        mode: "live" (real-time loop, follow-ups scheduled after action delays),
              "jump" (admin/manual advance, follow-ups queued immediately),
              "offline" (startup catch-up: only high-priority thinks, no broadcasts).
        """
        start = self.clock.get_sim_min(session)
        target = start + max(0, int(delta_min))
        summary = SimStepSummary(sim_min_start=start, sim_min_end=target)

        cur = start
        while cur < target:
            chunk = min(max(1, tick_size_min), target - cur)
            cur = self.clock.advance(session, chunk)
            await self._process_tick(
                session,
                sim_min=cur,
                delta_min=chunk,
                brain=brain,
                npc_ids=npc_ids,
                summary=summary,
                broadcast=broadcast and not offline,
                offline=offline,
                mode=mode,
            )

        summary.sim_min_end = cur
        session.flush()
        return summary

    async def process_live_tick(
        self,
        session: Session,
        *,
        sim_min: int,
        delta_min: int,
        brain: NPCBrain | None,
        npc_ids: list[str] | None = None,
        tick_size_min: int = 30,
        broadcast: bool = True,
        offline: bool = False,
    ) -> SimStepSummary:
        """Process an already-advanced clock interval (used by the realtime loop)."""
        summary = SimStepSummary(sim_min_start=sim_min - max(0, delta_min), sim_min_end=sim_min)
        if delta_min <= 0:
            return summary
        start = sim_min - delta_min
        cur = start
        while cur < sim_min:
            chunk = min(max(1, tick_size_min), sim_min - cur)
            cur += chunk
            await self._process_tick(
                session,
                sim_min=cur,
                delta_min=chunk,
                brain=brain,
                npc_ids=npc_ids,
                summary=summary,
                broadcast=broadcast and not offline,
                offline=offline,
                mode="offline" if offline else "live",
            )
        summary.sim_min_end = sim_min
        session.flush()
        return summary

    # ------------------------------------------------------------ tick engine
    @staticmethod
    def _schedule_key(sched: Schedule | None) -> tuple[Any, ...] | None:
        if sched is None:
            return None
        return (sched.start_min, sched.end_min, sched.activity, sched.place_id, sched.priority)

    def _target_place_for_need(
        self,
        session: Session,
        npc: NPC,
        state: NPCState,
        need: str,
        urgent_activity: str,
        sim_min: int,
    ) -> str | None:
        minute_of_day = sim_min % 1440
        if need == "energy":
            return npc.home_place_id or state.place_id
        if need == "hunger":
            cafe = session.get(Place, "cafe")
            if cafe is not None and 420 <= minute_of_day < 1200:
                return "cafe"
            return npc.home_place_id or state.place_id
        if need == "social":
            if session.get(Place, "town_square") is not None:
                return "town_square"
            return state.place_id
        return state.place_id

    def _needs_satisfied(self, need: str, needs: dict[str, float]) -> bool:
        if need == "energy":
            return float(needs.get("energy", 1.0)) >= 0.88
        if need == "hunger":
            return float(needs.get("hunger", 0.0)) <= 0.35
        if need == "social":
            return float(needs.get("social", 1.0)) >= 0.60
        return True

    def _start_activity(
        self,
        session: Session,
        *,
        npc: NPC,
        state: NPCState,
        activity: str,
        place_id: str | None,
        sim_min: int,
        summary: SimStepSummary,
        broadcast: bool,
        goal: str | None = None,
    ) -> bool:
        """Apply a Tier-0 activity transition, planning a real walk when needed."""
        old_activity = state.activity
        old_place = state.place_id
        old_sleeping = bool(state.is_sleeping)

        place_id = place_id or state.place_id
        place = session.get(Place, place_id) if place_id else None
        place_name = place.name if place else place_id
        label = describe_activity(activity, place_name)

        state.activity = activity
        state.is_sleeping = 1 if activity == "sleep" else 0
        if goal:
            state.current_goal = goal
        state.updated_sim_min = sim_min

        moved = bool(place_id and place_id != old_place)
        plan_dict: dict[str, Any] | None = None
        sent_move = False
        if moved:
            resolved = self.world.resolve_target_tile(session, place_id) if place_id else None
            if resolved is not None:
                dest_place, gx, gy = resolved
                sx, sy = state.tile_x or 25, state.tile_y or 8
                plan = self.world.map.find_path((sx, sy), (gx, gy))
                if plan is not None:
                    dest_x, dest_y = plan.waypoints[-1]
                    state.place_id = dest_place
                    state.tile_x = dest_x
                    state.tile_y = dest_y
                    ends_sim_min = sim_min + max(1, int(plan.eta_sim_min + 0.999))
                    plan_dict = {
                        "target": place_id,
                        "place_id": dest_place,
                        "place_name": place_name,
                        "tile_x": dest_x,
                        "tile_y": dest_y,
                        "waypoints": plan.to_pixel_waypoints(),
                        "distance_tiles": plan.distance_tiles,
                        "eta_sim_min": plan.eta_sim_min,
                        "started_sim_min": sim_min,
                        "ends_sim_min": ends_sim_min,
                        "activity": activity,
                        "activity_label": label,
                    }
                    state.current_action_json = json.dumps(plan_dict)
                    if broadcast:
                        sent_move = True
                        summary.broadcasts.append(
                            (
                                "npc_action",
                                {"npc_id": npc.id, "action": "move_to", "plan": plan_dict},
                            )
                        )
                else:
                    state.place_id = place_id
                    state.current_action_json = None
            else:
                state.place_id = place_id
                state.current_action_json = None
        else:
            state.current_action_json = None

        changed = (
            old_activity != state.activity
            or old_place != state.place_id
            or old_sleeping != bool(state.is_sleeping)
        )
        if changed and broadcast and not sent_move:
            summary.broadcasts.append(
                (
                    "npc_action",
                    {
                        "npc_id": npc.id,
                        "action": "activity",
                        "plan": {
                            "activity": activity,
                            "activity_label": label,
                            "place_id": state.place_id,
                            "tile_x": state.tile_x,
                            "tile_y": state.tile_y,
                            "is_sleeping": bool(state.is_sleeping),
                        },
                    },
                )
            )
        if changed:
            EventBus.record_event(
                session,
                sim_min=sim_min,
                event_type="schedule_change" if not goal else "need_threshold",
                actors=[npc.id],
                place_id=state.place_id,
                description=(
                    f"{npc.name} switched to {activity} at {state.place_id}."
                    + (f" Goal: {goal}." if goal else "")
                ),
                importance=0.2 if not goal else 0.3,
            )
        return changed

    @staticmethod
    def _expire_tier0_move_plan(state: NPCState, sim_min: int) -> None:
        """Clear a completed schedule/need walk plan so it cannot replay on reconnect."""
        if not state.current_action_json:
            return
        try:
            plan = json.loads(state.current_action_json)
        except (TypeError, ValueError, json.JSONDecodeError):
            return
        ends = plan.get("ends_sim_min") if isinstance(plan, dict) else None
        if ends is not None and sim_min >= int(ends):
            state.current_action_json = None

    def _drain_adapter_broadcasts(self, brain: NPCBrain, summary: SimStepSummary) -> None:
        adapter = getattr(brain, "world", None)
        taker = getattr(adapter, "take_pending_broadcasts", None)
        if callable(taker):
            summary.broadcasts.extend(taker())

    async def _process_tick(
        self,
        session: Session,
        *,
        sim_min: int,
        delta_min: int,
        brain: NPCBrain | None,
        npc_ids: list[str] | None,
        summary: SimStepSummary,
        broadcast: bool = False,
        offline: bool = False,
        mode: str = "jump",
    ) -> None:
        # Active set: explicitly requested NPCs, scheduled NPCs, or NPCs with queued thinks.
        if npc_ids is not None:
            active_ids = list(npc_ids)
        else:
            # Process every persistent resident state, even if an NPC has no
            # schedule rows yet, so needs/urgent overrides never silently freeze.
            active_ids = list(session.scalars(select(NPCState.npc_id)))

        set_session_services(session, self.comm_services)
        session.info["think_scheduler"] = self.scheduler
        query = select(NPCState)
        if active_ids:
            query = query.where(NPCState.npc_id.in_(active_ids))
        else:
            query = query.where(NPCState.npc_id == "__none__")
        states = list(session.scalars(query))

        day = sim_min // 1440
        # Advance deterministic crop growth timers (Tier 0, zero tokens).
        for crop in session.scalars(select(WorldObject).where(WorldObject.type == "crop")):
            c_state = json.loads(crop.state_json or "{}")
            if c_state.get("stage") == "growing":
                c_state["growth_min"] = int(c_state.get("growth_min", 0)) + max(0, int(delta_min))
                harvest_every = int(c_state.get("harvest_every_min", 720))
                if c_state["growth_min"] >= harvest_every:
                    c_state["stage"] = "ready"
                crop.state_json = json.dumps(c_state)

        for st in states:
            npc = session.get(NPC, st.npc_id)
            if npc is None:
                continue

            # Nightly memory consolidation while sleeping (originals never deleted).
            if bool(st.is_sleeping) and self._last_consolidated_day.get(st.npc_id) != day:
                from app.memory.consolidation import consolidate_npc_memories

                self._last_consolidated_day[st.npc_id] = day
                consolidate_npc_memories(session, npc_id=st.npc_id, sim_min=sim_min)

            needs = self.needs.step(st, delta_min)
            active_task = bool((st.current_intent or "").strip())
            self._expire_tier0_move_plan(st, sim_min)
            sched = get_active_schedule(session, st.npc_id, sim_min)

            # 1. Clear a need override once the need recovered or the schedule covers it.
            override = self._need_override.get(st.npc_id)
            if override is None:
                persisted_override = _meta_get(session, f"need_override:{st.npc_id}")
                if persisted_override:
                    self._need_override[st.npc_id] = persisted_override
                    override = persisted_override
            if override is not None:
                sched_activity = sched.activity if sched is not None else None
                if self._needs_satisfied(override, needs) or sched_activity == NEED_TO_ACTIVITY.get(override):
                    cleared_override = override
                    self._need_override.pop(st.npc_id, None)
                    _meta_set(session, f"need_override:{st.npc_id}", "")
                    prev_goal = _meta_get(session, f"need_override_prev_goal:{st.npc_id}")
                    if (st.current_goal or "") == NEED_GOALS.get(override):
                        st.current_goal = prev_goal or None
                    _meta_set(session, f"need_override_prev_goal:{st.npc_id}", "")
                    override = None
                    # No schedule will take over for unscheduled NPCs; don't leave them
                    # stuck sleeping/eating after the need is satisfied.
                    if sched is None and not active_task:
                        fallback = "idle" if cleared_override == "energy" else "idle"
                        if st.activity in ("sleep", "rest", "eat") and st.activity != fallback:
                            self._start_activity(
                                session,
                                npc=npc,
                                state=st,
                                activity=fallback,
                                place_id=st.place_id,
                                sim_min=sim_min,
                                summary=summary,
                                broadcast=broadcast,
                            )

            # Safety: wake NPCs stuck sleeping when no sleep schedule/override applies.
            if (
                override is None
                and not active_task
                and bool(st.is_sleeping)
                and (sched is None or sched.activity != "sleep")
            ):
                self._start_activity(
                    session,
                    npc=npc,
                    state=st,
                    activity="idle",
                    place_id=st.place_id,
                    sim_min=sim_min,
                    summary=summary,
                    broadcast=broadcast,
                )

            # 2. Schedules (skipped while the NPC is carrying out an explicit task
            #    or an unsatisfied urgent need override).
            if sched is not None and override is None and not active_task:
                key = self._schedule_key(sched)
                unchanged_key = self._last_schedule_key.get(st.npc_id) == key
                mismatch = (
                    st.activity != sched.activity
                    or st.place_id != sched.place_id
                    or bool(st.is_sleeping) != (sched.activity == "sleep")
                )
                apply_schedule = not unchanged_key or mismatch
                if apply_schedule and unchanged_key and mismatch:
                    try:
                        last_update = int(st.updated_sim_min or 0)
                    except (TypeError, ValueError):
                        last_update = 0
                    if sim_min - last_update < SCHEDULE_RESUME_GRACE_MIN:
                        apply_schedule = False
                if apply_schedule:
                    self._last_schedule_key[st.npc_id] = key
                    changed = self._start_activity(
                        session,
                        npc=npc,
                        state=st,
                        activity=sched.activity,
                        place_id=sched.place_id,
                        sim_min=sim_min,
                        summary=summary,
                        broadcast=broadcast,
                    )
                    if changed:
                        summary.tier0_transitions += 1
                        summary.events_emitted.append(
                            f"schedule:{st.npc_id}:{sched.activity}@{sched.place_id}"
                        )

            # 3. Daily planning call on (wake-up / first tick of the sim day).
            # Runs after schedule application so wake-up clears is_sleeping, and
            # before urgent-need overrides so a need goal can temporarily take
            # precedence and then restore the daily-plan priority.
            planned_day = self._last_planned_day.get(st.npc_id)
            if planned_day is None:
                raw_planned = _meta_get(session, f"daily_plan_day:{st.npc_id}")
                if raw_planned.strip().lstrip("-").isdigit():
                    planned_day = int(raw_planned)
                    self._last_planned_day[st.npc_id] = planned_day
            if (
                brain is not None
                and not offline
                and not bool(st.is_sleeping)
                and planned_day != day
                and (sim_min % 1440) >= 420
            ):
                self._last_planned_day[st.npc_id] = day
                _meta_set(session, f"daily_plan_day:{st.npc_id}", str(day))
                plan_out = await self._run_daily_plan(session, npc, st, brain, sim_min, summary)
                if plan_out:
                    summary.daily_plans_created += 1

            # 4. Urgent need threshold (Tier 0 utility override).
            if override is None and not active_task:
                urgent = self.needs.pick_urgent_need(needs)
                if urgent is not None and st.activity != urgent.activity:
                    place_id = self._target_place_for_need(
                        session, npc, st, urgent.need, urgent.activity, sim_min
                    )
                    self._need_override[st.npc_id] = urgent.need
                    _meta_set(session, f"need_override:{st.npc_id}", urgent.need)
                    _meta_set(
                        session,
                        f"need_override_prev_goal:{st.npc_id}",
                        st.current_goal or "",
                    )
                    changed = self._start_activity(
                        session,
                        npc=npc,
                        state=st,
                        activity=urgent.activity,
                        place_id=place_id,
                        sim_min=sim_min,
                        summary=summary,
                        broadcast=broadcast,
                        goal=urgent.goal,
                    )
                    if changed:
                        summary.tier0_transitions += 1
                        summary.events_emitted.append(
                            f"need:{st.npc_id}:{urgent.need}->{urgent.activity}@{place_id}"
                        )

        # 4b. NPC<->NPC meeting trigger and whole-exchange conversation.
        if brain is not None and not offline and self.comm_config.enabled:
            try:
                conv = await self.conversation.maybe_meet(
                    session,
                    sim_min=sim_min,
                    brain=brain,
                    active_ids=active_ids,
                    broadcast=broadcast and not offline,
                )
            except Exception:
                conv = {"conversations": 0, "broadcasts": [], "thinks": [], "events": []}
            for msg_type, payload in conv.get("broadcasts", []):
                summary.broadcasts.append((msg_type, payload))
            for ev_desc in conv.get("events", []):
                summary.events_emitted.append(ev_desc)
            for think in conv.get("thinks", []):
                self.scheduler.enqueue(
                    npc_id=think["npc_id"],
                    trigger=think.get("trigger", "npc_conversation"),
                    observation=think.get("observation", ""),
                    priority=think.get("priority", PRIORITY_NORMAL),
                )

        # 4c. Promise lifecycle: check fulfillment against world state and due times.
        if self.comm_config.enabled:
            lifecycle = self.comm_services.promises.check_lifecycle(session, sim_min=sim_min)
            for promise in lifecycle.get("fulfilled", []):
                summary.events_emitted.append(f"promise_fulfilled:{promise.from_npc_id}:{promise.task_key}")
            for promise in lifecycle.get("broken", []):
                summary.events_emitted.append(f"promise_broken:{promise.from_npc_id}:{promise.task_key}")

        # 5. Drain queued ThinkScheduler jobs (highest priority first).
        offline_cfg = _offline_limits()
        deferred_fallback_retries: list[dict[str, Any]] = []
        while brain is not None:
            job = self.scheduler.pop_next()
            if job is None:
                break
            policy = get_trigger_policy(job.trigger)
            if not policy.uses_llm:
                self.scheduler.mark_done(job.npc_id)
                continue
            if offline:
                if (
                    job.priority < PRIORITY_HIGH
                    or summary.offline_thinks_run >= offline_cfg["max_calls"]
                ):
                    self.scheduler.mark_done(job.npc_id)
                    continue
            try:
                out = await brain.think(
                    session,
                    npc_id=job.npc_id,
                    sim_min=sim_min,
                    trigger=job.trigger,
                    observation=job.observation,
                )
                summary.llm_thinks_run += 1
                if offline:
                    summary.offline_thinks_run += 1
                self._drain_adapter_broadcasts(brain, summary)

                execution_ok = bool(getattr(out, "execution_ok", True))
                if out.used_fallback or not execution_ok:
                    fails = self._consecutive_failures.get(job.npc_id, 0) + 1
                    self._consecutive_failures[job.npc_id] = fails
                    if fails >= self.max_consecutive_failures:
                        summary.retries_guarded += 1
                        EventBus.record_event(
                            session,
                            sim_min=sim_min,
                            event_type="retry_guard_wait",
                            actors=[job.npc_id],
                            description=(
                                f"Retry guard triggered after {fails} consecutive failures; waiting."
                            ),
                            result="failure",
                            importance=0.6,
                        )
                        self._consecutive_failures[job.npc_id] = 0
                        failed_state = session.get(NPCState, job.npc_id)
                        if failed_state is not None:
                            failed_state.current_intent = None
                    elif not execution_ok and not offline:
                        # Decision was rejected by validation or failed in the world:
                        # record the observation and replan on the next loop.
                        self.scheduler.enqueue(
                            npc_id=job.npc_id,
                            trigger="action_failed",
                            observation=(
                                f"Action failed: {out.observation}. "
                                f"Previous intent: {job.observation}"
                            ),
                            priority=PRIORITY_NORMAL,
                        )
                    elif not offline and (out.used_fallback or job.trigger == "action_failed"):
                        # Transient LLM/provider fallback must not strand a resident
                        # forever with a stale intent. Retry on the next tick (not
                        # inside this drain loop) and let the consecutive-failure
                        # guard release the intent after the configured threshold.
                        deferred_fallback_retries.append(
                            {
                                "npc_id": job.npc_id,
                                "trigger": "action_failed",
                                "observation": (
                                    "Decision attempt failed (provider fallback). "
                                    f"Previous intent: {job.observation}"
                                ),
                                "priority": PRIORITY_NORMAL,
                            }
                        )
                else:
                    self._consecutive_failures[job.npc_id] = 0
                    next_intent = (out.decision.next_intent or "").strip() if out.decision else ""
                    if next_intent:
                        await self._queue_followup(
                            session,
                            job=job,
                            out=out,
                            sim_min=sim_min,
                            summary=summary,
                            mode=mode,
                        )
                    else:
                        self._followup_count.pop(job.npc_id, None)
            finally:
                self.scheduler.mark_done(job.npc_id)

        for retry in deferred_fallback_retries:
            self.scheduler.enqueue(**retry)

    async def _queue_followup(
        self,
        session: Session,
        *,
        job: Any,
        out: Any,
        sim_min: int,
        summary: SimStepSummary,
        mode: str,
    ) -> None:
        npc_id = out.decision and job.npc_id
        if not npc_id:
            return
        sim_day = sim_min // 1440
        last_min = self._followup_sim_min.get(npc_id)
        if (
            last_min is None
            or sim_day != last_min // 1440
            or sim_min - last_min > 120
        ):
            self._followup_count[npc_id] = 0
        count = self._followup_count.get(npc_id, 0) + 1
        self._followup_count[npc_id] = count
        self._followup_sim_min[npc_id] = sim_min
        if count > 12:
            # Hard safety cap against runaway LLM action chains.
            self._followup_count.pop(npc_id, None)
            return

        next_intent = (out.decision.next_intent or "").strip()
        observation = (
            f"Previous step: {out.observation}. Next intent: {next_intent}"
        )
        if mode == "live":
            delay_sec = _action_pause_seconds(out.decision, session, npc_id)
            summary.followups.append(
                {
                    "npc_id": npc_id,
                    "delay_sec": delay_sec,
                    "trigger": "meaningful_completion",
                    "observation": observation,
                    "priority": PRIORITY_NORMAL,
                }
            )
        elif mode == "offline":
            return
        else:
            self.scheduler.enqueue(
                npc_id=npc_id,
                trigger="meaningful_completion",
                observation=observation,
                priority=PRIORITY_NORMAL,
            )

    async def _run_daily_plan(
        self,
        session: Session,
        npc: NPC,
        state: NPCState,
        brain: NPCBrain,
        sim_min: int,
        summary: SimStepSummary | None = None,
    ) -> bool:
        prompt = (
            f"Plan today's top 3 priorities for {npc.name} ({npc.profession}). "
            f"Goals: {npc.long_term_goals_json}. Needs: {state.needs_json}. "
            'Return JSON: {"priorities":["...","...","..."],"summary":"..."}'
        )
        routed = await brain.router.generate_structured(
            purpose="planning",
            messages=[
                {"role": "system", "content": "Return a single valid JSON object only."},
                {"role": "user", "content": prompt},
            ],
            schema_cls=DailyPlan,
            npc_id=npc.id,
            sim_min=sim_min,
            session=session,
        )
        if routed.parsed is None or not routed.parsed.priorities:
            return False
        priorities = [p.strip() for p in routed.parsed.priorities if p and p.strip()][:3]
        if not priorities:
            return False
        state.current_goal = priorities[0]
        self.memory_store.write(
            session,
            npc_id=npc.id,
            text=f"Daily plan ({format_sim_time(sim_min)}): " + "; ".join(priorities),
            sim_min=sim_min,
            importance=compute_importance("task_completed", goal_relevant=True),
            people=[npc.id],
            location_id=state.place_id,
            emotion=state.mood,
        )
        return True


def _offline_limits() -> dict[str, int]:
    try:
        from app.config import get_settings

        budget = get_settings().llm_config.get("budget", {})
        max_calls = int(budget.get("offline_catchup_max_calls", 20))
    except Exception:
        max_calls = 20
    return {"max_calls": max(0, max_calls)}


def _action_pause_seconds(decision: Any, session: Session, npc_id: str) -> float:
    """Real-time delay before the next continuation step so the client can animate it."""
    try:
        from app.world.scheduler import action_scheduler

        state = session.get(NPCState, npc_id)
        if state is not None:
            delay = action_scheduler.delay_for_action(decision, state)
        else:
            delay = 0.6
        return float(max(0.25, min(10.0, delay)))
    except Exception:
        return 0.6


sim_engine = SimEngine()
