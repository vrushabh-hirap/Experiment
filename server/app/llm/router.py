from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TypeVar

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.brain.context_builder import PROMPT_VERSION
from app.brain.parsers import parse_model_json
from app.config import get_settings
from app.db.models import LLMCall
from app.llm.providers.base import LLMProvider, LLMResult, ProviderError
from app.llm.providers.openai_compat import OpenAICompatProvider

T = TypeVar("T", bound=BaseModel)


@dataclass
class RoutedResponse[T: BaseModel]:
    parsed: T | None
    used_fallback: bool
    provider: str
    model: str
    tier: int
    request_id: str


class LLMRouter:
    def __init__(
        self,
        providers: dict[str, LLMProvider] | None = None,
        routing: dict[str, list[str]] | None = None,
        limits: dict[str, dict] | None = None,
        budget: dict | None = None,
    ) -> None:
        settings = get_settings()
        llm_cfg = settings.llm_config
        provider_cfgs = llm_cfg.get("providers", {})

        if providers is not None:
            self.providers = providers
        else:
            self.providers = {}
            for name, cfg in provider_cfgs.items():
                tier = 1 if name == "ollama" else 2
                p = OpenAICompatProvider(
                    name=name,
                    base_url=cfg["base_url"],
                    model=cfg["model"],
                    tier=tier,
                    api_key_env=cfg.get("api_key_env"),
                    json_mode=bool(cfg.get("json_mode", True)),
                )
                if p.is_configured():
                    self.providers[name] = p

        self.routing = routing or llm_cfg.get("routing", {})
        if limits is not None:
            self.limits = limits
        elif providers is not None:
            # Injected fake/test providers are not subject to real provider quotas
            # unless the caller supplies limits explicitly.
            self.limits = {}
        else:
            self.limits = {
                name: dict(cfg.get("limits", {}))
                for name, cfg in provider_cfgs.items()
            }
        if budget is not None:
            self.budget = budget
        elif providers is not None:
            self.budget = {}
        else:
            self.budget = dict(llm_cfg.get("budget", {}))

        self._cooldowns: dict[str, float] = {}
        # provider -> deque[(monotonic_time, tokens)] for the current 60s window
        self._recent: dict[str, deque[tuple[float, int]]] = {}
        # (provider, UTC date) -> [calls, tokens]
        self._provider_day_usage: dict[tuple[str, str], list[int]] = {}
        # sim day -> [cloud calls, cloud tokens]
        self._sim_day_usage: dict[int, list[int]] = {}
        # (provider, event loop id) -> Semaphore, so a router can be shared safely
        self._semaphores: dict[tuple[str, int], asyncio.Semaphore] = {}

    def _is_in_cooldown(self, name: str) -> bool:
        until = self._cooldowns.get(name, 0.0)
        return time.monotonic() < until

    @staticmethod
    def _utc_day() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _prune_recent(self, name: str, now: float) -> deque[tuple[float, int]]:
        recent = self._recent.setdefault(name, deque())
        while recent and now - recent[0][0] >= 60.0:
            recent.popleft()
        return recent

    def _get_semaphore(self, name: str) -> asyncio.Semaphore | None:
        concurrency = self.limits.get(name, {}).get("concurrency")
        if not concurrency:
            return None
        limit = max(1, int(concurrency))
        key = (name, id(asyncio.get_running_loop()))
        sem = self._semaphores.get(key)
        if sem is None:
            sem = asyncio.Semaphore(limit)
            self._semaphores[key] = sem
        return sem

    def _provider_allows(
        self,
        provider: LLMProvider,
        purpose: str,
        estimated_tokens: int,
        sim_min: int,
    ) -> bool:
        if self._is_in_cooldown(provider.name):
            return False

        limits = self.limits.get(provider.name, {})
        now = time.monotonic()
        recent = self._prune_recent(provider.name, now)
        rpm = limits.get("rpm")
        if rpm is not None and len(recent) >= int(rpm):
            return False
        tpm = limits.get("tpm")
        if tpm is not None and sum(tokens for _, tokens in recent) + estimated_tokens > int(tpm):
            return False

        day_calls, day_tokens = self._provider_day_usage.get(
            (provider.name, self._utc_day()), [0, 0]
        )
        rpd = limits.get("rpd")
        if rpd is not None and day_calls >= int(rpd):
            return False
        tpd = limits.get("tpd")
        if tpd is not None and day_tokens + estimated_tokens > int(tpd):
            return False

        if provider.tier >= 2 and self.budget:
            sim_day = int(sim_min) // 1440
            cloud_calls, cloud_tokens = self._sim_day_usage.get(sim_day, [0, 0])
            max_calls = self.budget.get("max_cloud_calls_per_sim_day")
            max_tokens = self.budget.get("max_cloud_tokens_per_sim_day")
            if max_calls is not None and cloud_calls >= int(max_calls):
                return False
            if max_tokens is not None and cloud_tokens + estimated_tokens > int(max_tokens):
                return False
            if purpose != "dialogue" and max_calls is not None:
                reserve = float(self.budget.get("reserve_ratio_for_dialogue", 0.0) or 0.0)
                background_cap = int(int(max_calls) * (1.0 - reserve))
                if cloud_calls >= background_cap:
                    return False
        return True

    def _record_attempt(
        self,
        provider: LLMProvider,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        sim_min: int,
    ) -> None:
        now = time.monotonic()
        total_tokens = max(0, int(prompt_tokens or 0)) + max(0, int(completion_tokens or 0))
        self._recent.setdefault(provider.name, deque()).append((now, total_tokens))

        day_key = (provider.name, self._utc_day())
        day_usage = self._provider_day_usage.setdefault(day_key, [0, 0])
        day_usage[0] += 1
        day_usage[1] += total_tokens

        if provider.tier >= 2:
            sim_day = int(sim_min) // 1440
            sim_usage = self._sim_day_usage.setdefault(sim_day, [0, 0])
            sim_usage[0] += 1
            sim_usage[1] += total_tokens

    def _log_call(
        self,
        session: Session | None,
        *,
        run_id: str | None,
        request_id: str,
        npc_id: str,
        purpose: str,
        tier: int,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int,
        success: bool,
        parse_ok: bool,
        schema_ok: bool,
        error: str | None,
        attempt: int,
        sim_min: int,
    ) -> None:
        if session is None:
            return
        session.add(
            LLMCall(
                run_id=run_id,
                request_id=request_id,
                npc_id=npc_id,
                purpose=f"{purpose}:{PROMPT_VERSION}",
                tier=tier,
                provider=provider,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                success=1 if success else 0,
                parse_ok=1 if parse_ok else 0,
                schema_ok=1 if schema_ok else 0,
                error=error,
                attempt=attempt,
                sim_min=sim_min,
            )
        )
        session.flush()

    async def generate_structured(
        self,
        *,
        purpose: str,
        messages: list[dict[str, str]],
        schema_cls: type[T],
        npc_id: str,
        sim_min: int,
        session: Session | None = None,
        run_id: str | None = None,
        max_tokens: int = 600,
        timeout_sec: float = 8.0,
        total_timeout_sec: float | None = None,
    ) -> RoutedResponse[T]:
        request_id = uuid.uuid4().hex[:12]
        order = self.routing.get(purpose) or list(self.providers.keys())
        attempt = 0
        deadline = (
            time.monotonic() + float(total_timeout_sec)
            if total_timeout_sec is not None
            else None
        )
        estimated_tokens = (
            sum(len(str(m.get("content", ""))) for m in messages) // 4 + max_tokens
        )

        for provider_name in order:
            provider = self.providers.get(provider_name)
            if provider is None:
                continue
            if not self._provider_allows(provider, purpose, estimated_tokens, sim_min):
                continue

            cur_messages = list(messages)
            for repair_round in range(2):
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    call_timeout = min(float(timeout_sec), remaining)
                else:
                    call_timeout = float(timeout_sec)

                if not self._provider_allows(provider, purpose, estimated_tokens, sim_min):
                    break

                attempt += 1
                try:
                    async def _invoke() -> LLMResult:
                        sem = self._get_semaphore(provider.name)
                        if sem is None:
                            return await provider.generate(
                                cur_messages,
                                max_tokens=max_tokens,
                                timeout_sec=call_timeout,
                            )
                        async with sem:
                            return await provider.generate(
                                cur_messages,
                                max_tokens=max_tokens,
                                timeout_sec=call_timeout,
                            )

                    res: LLMResult = await asyncio.wait_for(_invoke(), timeout=call_timeout)
                except (ProviderError, asyncio.TimeoutError) as exc:
                    if isinstance(exc, asyncio.TimeoutError):
                        err = ProviderError(
                            f"Timeout calling {provider.name} after {call_timeout:.1f}s",
                            status_code=504,
                            retry_after_sec=15,
                        )
                    else:
                        err = exc
                    if err.status_code in {429, 500, 502, 503, 504}:
                        self._cooldowns[provider_name] = (
                            time.monotonic() + err.retry_after_sec
                        )
                    self._record_attempt(
                        provider, prompt_tokens=0, completion_tokens=0, sim_min=sim_min
                    )
                    self._log_call(
                        session,
                        run_id=run_id,
                        request_id=request_id,
                        npc_id=npc_id,
                        purpose=purpose,
                        tier=provider.tier,
                        provider=provider.name,
                        model=provider.model,
                        prompt_tokens=0,
                        completion_tokens=0,
                        latency_ms=0,
                        success=False,
                        parse_ok=False,
                        schema_ok=False,
                        error=str(err),
                        attempt=attempt,
                        sim_min=sim_min,
                    )
                    break

                self._record_attempt(
                    provider,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                    sim_min=sim_min,
                )
                parsed, parse_ok, schema_ok, err = parse_model_json(res.content, schema_cls)
                self._log_call(
                    session,
                    run_id=run_id,
                    request_id=request_id,
                    npc_id=npc_id,
                    purpose=purpose,
                    tier=res.tier,
                    provider=res.provider,
                    model=res.model,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                    latency_ms=res.latency_ms,
                    success=(parsed is not None),
                    parse_ok=parse_ok,
                    schema_ok=schema_ok,
                    error=err,
                    attempt=attempt,
                    sim_min=sim_min,
                )

                if parsed is not None:
                    return RoutedResponse(
                        parsed=parsed,
                        used_fallback=False,
                        provider=res.provider,
                        model=res.model,
                        tier=res.tier,
                        request_id=request_id,
                    )

                if repair_round == 0:
                    cur_messages = cur_messages + [
                        {"role": "assistant", "content": res.content},
                        {
                            "role": "user",
                            "content": f"Your previous reply was invalid: {err}. Return JSON only.",
                        },
                    ]

            if deadline is not None and time.monotonic() >= deadline:
                break

        return RoutedResponse(
            parsed=None,
            used_fallback=True,
            provider="tier0_fallback",
            model="safe_default",
            tier=0,
            request_id=request_id,
        )
