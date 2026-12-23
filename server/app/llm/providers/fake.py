from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.llm.providers.base import LLMResult, ProviderError


class FakeLLMProvider:
    """Deterministic LLM provider for unit and scenario tests."""

    def __init__(
        self,
        *,
        name: str = "fake",
        model: str = "fake-v1",
        tier: int = 2,
        handler: Callable[[list[dict[str, str]]], str | Exception] | None = None,
        responses: list[str | Exception] | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.tier = tier
        self._handler = handler
        self._responses: list[str | Exception] = list(responses or [])
        self.calls: list[list[dict[str, str]]] = []

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 250,
        temperature: float = 0.3,
        json_mode: bool = True,
        timeout_sec: float = 15.0,
    ) -> LLMResult:
        self.calls.append(messages)
        if self._responses:
            item = self._responses.pop(0)
        elif self._handler is not None:
            item = self._handler(messages)
        else:
            item = '{"action":"wait","duration_min":5,"reason":"default fake response"}'

        if isinstance(item, Exception):
            raise item

        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        return LLMResult(
            content=item,
            provider=self.name,
            model=self.model,
            tier=self.tier,
            prompt_tokens=max(1, prompt_chars // 4),
            completion_tokens=max(1, len(item) // 4),
            latency_ms=5,
        )
