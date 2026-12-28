from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.brain.loop import NPCBrain
from app.brain.world_adapter import DBWorldAdapter
from app.config import get_settings
from app.db.models import Event, LLMCall, NPCState, ProviderUsage
from app.db.session import get_db, get_write_lock
from app.llm.router import LLMRouter
from app.sim.engine import sim_engine
from app.world.events import event_bus

def verify_admin_token(x_admin_token: str | None = Header(default=None)) -> None:
    expected = (get_settings().admin_token or "").strip()
    if not expected:
        return
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Token header.")


router = APIRouter(
    prefix="/api/admin",
    tags=["admin"],
    dependencies=[Depends(verify_admin_token)],
)


class SimControlRequest(BaseModel):
    paused: bool | None = None
    speed: float | None = Field(default=None, gt=0.0, le=3600.0)
    advance_min: int | None = Field(default=None, ge=0, le=4320)


class InjectEventRequest(BaseModel):
    type: str = Field(..., min_length=1, max_length=64)
    payload: dict[str, Any] = Field(default_factory=dict)
    place_id: str | None = None


@router.post("/sim/control")
async def control_sim(req: SimControlRequest) -> dict[str, Any]:
    async with get_write_lock():
        with get_db() as session:
            clock_state = sim_engine.clock.set_control(
                session, paused=req.paused, speed=req.speed
            )
            step_summary = None
            if req.advance_min and req.advance_min > 0:
                brain = NPCBrain(LLMRouter(), world_adapter=DBWorldAdapter())
                summary = await sim_engine.step_minutes(
                    session,
                    delta_min=req.advance_min,
                    brain=brain,
                    mode="jump",
                    broadcast=True,
                )
                step_summary = {
                    "sim_min_start": summary.sim_min_start,
                    "sim_min_end": summary.sim_min_end,
                    "tier0_transitions": summary.tier0_transitions,
                    "daily_plans_created": summary.daily_plans_created,
                    "llm_thinks_run": summary.llm_thinks_run,
                    "retries_guarded": summary.retries_guarded,
                }
                clock_state = sim_engine.clock.get_state(session)
            session.commit()
    if step_summary is not None:
        for msg_type, payload in summary.broadcasts:
            await event_bus.publish(msg_type, payload)
    await event_bus.publish("clock", clock_state)
    return {"clock": clock_state, "step_summary": step_summary}


@router.post("/events/inject")
async def inject_event(req: InjectEventRequest) -> dict[str, Any]:
    async with get_write_lock():
        with get_db() as session:
            ev_id = sim_engine.inject_event(
                session,
                event_type=req.type,
                payload=req.payload,
                place_id=req.place_id,
            )
            session.commit()
            return {"event_id": ev_id, "queue_len": sim_engine.scheduler.queue_len()}


@router.get("/llm/usage")
def get_llm_usage() -> dict[str, Any]:
    budget = get_settings().llm_config.get("budget", {})
    with get_db() as session:
        rows = list(session.scalars(select(ProviderUsage)))
        usage = [
            {
                "provider": r.provider,
                "model": r.model,
                "usage_date": r.usage_date,
                "requests": r.requests,
                "tokens_in": r.tokens_in,
                "tokens_out": r.tokens_out,
                "cooldown_until": r.cooldown_until,
            }
            for r in rows
        ]
    return {"providers": usage, "budget": budget}


@router.get("/metrics")
def get_metrics() -> dict[str, Any]:
    with get_db() as session:
        total_calls = int(session.scalar(select(func.count()).select_from(LLMCall)) or 0)
        # Schema validity is measured over attempts that actually returned model
        # content; provider timeouts/rate-limits are tracked separately as calls.
        responded_calls = int(
            session.scalar(
                select(func.count()).select_from(LLMCall).where(LLMCall.completion_tokens > 0)
            )
            or 0
        )
        schema_ok = int(
            session.scalar(
                select(func.count()).select_from(LLMCall).where(
                    LLMCall.completion_tokens > 0, LLMCall.schema_ok == 1
                )
            )
            or 0
        )
        prompt_tokens = int(session.scalar(select(func.coalesce(func.sum(LLMCall.prompt_tokens), 0))) or 0)
        completion_tokens = int(session.scalar(select(func.coalesce(func.sum(LLMCall.completion_tokens), 0))) or 0)
        clock = sim_engine.clock.get_state(session)
        day_index = int(clock["sim_min"]) // 1440
        sim_day = day_index + 1  # display day matches "Day N" in sim_time_text
        day_start, day_end = day_index * 1440, (day_index + 1) * 1440
        day_calls = int(
            session.scalar(
                select(func.count()).select_from(LLMCall).where(
                    LLMCall.sim_min >= day_start, LLMCall.sim_min < day_end
                )
            )
            or 0
        )
        day_responded_calls = int(
            session.scalar(
                select(func.count()).select_from(LLMCall).where(
                    LLMCall.sim_min >= day_start,
                    LLMCall.sim_min < day_end,
                    LLMCall.completion_tokens > 0,
                )
            )
            or 0
        )
        day_schema_ok = int(
            session.scalar(
                select(func.count()).select_from(LLMCall).where(
                    LLMCall.sim_min >= day_start,
                    LLMCall.sim_min < day_end,
                    LLMCall.completion_tokens > 0,
                    LLMCall.schema_ok == 1,
                )
            )
            or 0
        )
        day_tokens = int(
            session.scalar(
                select(
                    func.coalesce(
                        func.sum(
                            func.coalesce(LLMCall.prompt_tokens, 0)
                            + func.coalesce(LLMCall.completion_tokens, 0)
                        ),
                        0,
                    )
                ).where(LLMCall.sim_min >= day_start, LLMCall.sim_min < day_end)
            )
            or 0
        )
        actions_finished = int(
            session.scalar(
                select(func.count()).select_from(Event).where(Event.type == "action_finished")
            )
            or 0
        )
        actions_failed = int(
            session.scalar(
                select(func.count()).select_from(Event).where(
                    Event.type.in_(["action_failed", "action_rejected"])
                )
            )
            or 0
        )
        transitions = int(
            session.scalar(
                select(func.count()).select_from(Event).where(
                    Event.type.in_(["schedule_change", "need_threshold"])
                )
            )
            or 0
        )
        latencies = sorted(
            int(v)
            for v in session.scalars(
                select(LLMCall.latency_ms).where(
                    LLMCall.latency_ms.is_not(None),
                    LLMCall.latency_ms > 0,
                )
            )
        )
    def _percentile(vals: list[int], pct: float) -> int:
        if not vals:
            return 0
        idx = min(len(vals) - 1, max(0, int(round((pct / 100.0) * (len(vals) - 1)))))
        return vals[idx]

    total_actions = actions_finished + actions_failed
    return {
        "clock": clock,
        "sim_day": sim_day,
        "queue_len": sim_engine.scheduler.queue_len(),
        "llm_calls": total_calls,
        "llm_calls_sim_day": day_calls,
        "tokens_sim_day": day_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_p50_ms": _percentile(latencies, 50.0),
        "latency_p95_ms": _percentile(latencies, 95.0),
        "schema_validity_rate": round(schema_ok / responded_calls, 4) if responded_calls else 1.0,
        "schema_validity_rate_sim_day": round(day_schema_ok / day_responded_calls, 4) if day_responded_calls else 1.0,
        "actions_finished": actions_finished,
        "actions_failed": actions_failed,
        "action_validity_rate": round(actions_finished / total_actions, 4) if total_actions else 1.0,
        "tier0_transitions": transitions,
    }
