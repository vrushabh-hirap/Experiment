from __future__ import annotations

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.db.models import Base, LLMCall
from app.llm.providers.base import ProviderError
from app.llm.providers.fake import FakeLLMProvider
from app.llm.router import LLMRouter
from app.schemas.actions import ActionDecision


def _make_session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'router.db'}", future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return Session()


async def test_router_repairs_invalid_json(tmp_path):
    session = _make_session(tmp_path)
    primary = FakeLLMProvider(
        name="groq",
        model="fake-groq",
        tier=2,
        responses=[
            "not valid json at all",
            '{"action":"move_to","target":"clinic_room_1","reason":"Check cabinet"}',
        ],
    )
    router = LLMRouter(providers={"groq": primary}, routing={"decision": ["groq"]})
    res = await router.generate_structured(
        purpose="decision",
        messages=[{"role": "user", "content": "decide"}],
        schema_cls=ActionDecision,
        npc_id="doctor_01",
        sim_min=540,
        session=session,
    )
    assert res.parsed is not None
    assert res.parsed.action == "move_to"
    assert not res.used_fallback

    calls = list(session.scalars(select(LLMCall).order_by(LLMCall.id)))
    assert len(calls) == 2
    assert calls[0].parse_ok == 0
    assert calls[1].parse_ok == 1 and calls[1].schema_ok == 1
    session.close()


async def test_router_failover_on_429(tmp_path):
    session = _make_session(tmp_path)
    primary = FakeLLMProvider(
        name="groq",
        model="fake-groq",
        tier=2,
        responses=[ProviderError("rate limit", status_code=429, retry_after_sec=60)],
    )
    backup = FakeLLMProvider(
        name="ollama",
        model="qwen2.5:1.5b-instruct",
        tier=1,
        responses=['{"action":"wait","duration_min":5,"reason":"backup ok"}'],
    )
    router = LLMRouter(
        providers={"groq": primary, "ollama": backup},
        routing={"decision": ["groq", "ollama"]},
    )
    res = await router.generate_structured(
        purpose="decision",
        messages=[{"role": "user", "content": "decide"}],
        schema_cls=ActionDecision,
        npc_id="doctor_01",
        sim_min=540,
        session=session,
    )
    assert res.parsed is not None
    assert res.provider == "ollama"
    assert res.tier == 1
    calls = list(session.scalars(select(LLMCall).order_by(LLMCall.id)))
    assert len(calls) == 2
    assert calls[0].success == 0
    assert calls[1].success == 1
    session.close()


async def test_router_cooldown_persists_across_calls():
    primary = FakeLLMProvider(
        name="groq",
        model="fake-groq",
        tier=2,
        responses=[ProviderError("rate limit", status_code=429, retry_after_sec=60)],
    )
    backup = FakeLLMProvider(
        name="ollama",
        model="qwen2.5:1.5b-instruct",
        tier=1,
        responses=[
            '{"action":"wait","duration_min":5,"reason":"backup one"}',
            '{"action":"wait","duration_min":5,"reason":"backup two"}',
        ],
    )
    router = LLMRouter(
        providers={"groq": primary, "ollama": backup},
        routing={"decision": ["groq", "ollama"]},
    )
    first = await router.generate_structured(
        purpose="decision",
        messages=[{"role": "user", "content": "first"}],
        schema_cls=ActionDecision,
        npc_id="doctor_01",
        sim_min=540,
    )
    second = await router.generate_structured(
        purpose="decision",
        messages=[{"role": "user", "content": "second"}],
        schema_cls=ActionDecision,
        npc_id="doctor_01",
        sim_min=541,
    )
    assert first.provider == "ollama" and second.provider == "ollama"
    assert len(primary.calls) == 1
    assert len(backup.calls) == 2


async def test_router_enforces_rpm_and_cloud_budget():
    primary = FakeLLMProvider(
        name="groq",
        model="fake-groq",
        tier=2,
        responses=[
            '{"action":"wait","duration_min":5,"reason":"one"}',
            '{"action":"wait","duration_min":5,"reason":"two"}',
            '{"action":"wait","duration_min":5,"reason":"three"}',
        ],
    )
    backup = FakeLLMProvider(
        name="ollama",
        model="qwen2.5:1.5b-instruct",
        tier=1,
        responses=[
            '{"action":"wait","duration_min":5,"reason":"backup one"}',
            '{"action":"wait","duration_min":5,"reason":"backup two"}',
            '{"action":"wait","duration_min":5,"reason":"backup three"}',
        ],
    )

    rpm_router = LLMRouter(
        providers={"groq": primary, "ollama": backup},
        routing={"decision": ["groq", "ollama"]},
        limits={"groq": {"rpm": 1}},
        budget={},
    )
    r1 = await rpm_router.generate_structured(
        purpose="decision",
        messages=[{"role": "user", "content": "one"}],
        schema_cls=ActionDecision,
        npc_id="doctor_01",
        sim_min=540,
    )
    r2 = await rpm_router.generate_structured(
        purpose="decision",
        messages=[{"role": "user", "content": "two"}],
        schema_cls=ActionDecision,
        npc_id="doctor_01",
        sim_min=541,
    )
    assert r1.provider == "groq"
    assert r2.provider == "ollama"
    assert len(primary.calls) == 1

    primary2 = FakeLLMProvider(
        name="groq",
        model="fake-groq",
        tier=2,
        responses=[
            '{"action":"wait","duration_min":5,"reason":"one"}',
            '{"action":"wait","duration_min":5,"reason":"two"}',
        ],
    )
    backup2 = FakeLLMProvider(
        name="ollama",
        model="qwen2.5:1.5b-instruct",
        tier=1,
        responses=[
            '{"action":"wait","duration_min":5,"reason":"backup one"}',
            '{"action":"wait","duration_min":5,"reason":"backup two"}',
        ],
    )
    budget_router = LLMRouter(
        providers={"groq": primary2, "ollama": backup2},
        routing={"dialogue": ["groq", "ollama"]},
        limits={},
        budget={
            "max_cloud_calls_per_sim_day": 1,
            "max_cloud_tokens_per_sim_day": 250000,
            "reserve_ratio_for_dialogue": 0.25,
        },
    )
    b1 = await budget_router.generate_structured(
        purpose="dialogue",
        messages=[{"role": "user", "content": "one"}],
        schema_cls=ActionDecision,
        npc_id="doctor_01",
        sim_min=540,
    )
    b2 = await budget_router.generate_structured(
        purpose="dialogue",
        messages=[{"role": "user", "content": "two"}],
        schema_cls=ActionDecision,
        npc_id="doctor_01",
        sim_min=541,
    )
    assert b1.provider == "groq"
    assert b2.provider == "ollama"
    assert len(primary2.calls) == 1


async def test_router_total_timeout_returns_safe_fallback():
    import asyncio
    import time

    from app.llm.providers.base import LLMResult

    class SlowProvider:
        name = "groq"
        model = "slow-model"
        tier = 2

        async def generate(self, messages, *, max_tokens=600, temperature=0.3, json_mode=True, timeout_sec=8.0):
            await asyncio.sleep(1.0)
            return LLMResult(
                content='{"action":"wait","duration_min":5,"reason":"late"}',
                provider=self.name,
                model=self.model,
                tier=self.tier,
                prompt_tokens=1,
                completion_tokens=1,
                latency_ms=1000,
            )

    router = LLMRouter(
        providers={"groq": SlowProvider()},
        routing={"decision": ["groq"]},
        limits={},
        budget={},
    )
    started = time.monotonic()
    res = await router.generate_structured(
        purpose="decision",
        messages=[{"role": "user", "content": "decide"}],
        schema_cls=ActionDecision,
        npc_id="doctor_01",
        sim_min=540,
        total_timeout_sec=0.1,
    )
    elapsed = time.monotonic() - started
    assert res.parsed is None
    assert res.used_fallback is True
    assert res.provider == "tier0_fallback"
    assert elapsed < 0.8
