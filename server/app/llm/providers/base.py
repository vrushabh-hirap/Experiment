from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResult:
    content: str
    provider: str
    model: str
    tier: int
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


class ProviderError(Exception):
    def __init__(self, message: str, *, status_code: int | None = None, retry_after_sec: int = 60) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_sec = retry_after_sec


class LLMProvider(Protocol):
    name: str
    model: str
    tier: int

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 600,
        temperature: float = 0.3,
        json_mode: bool = True,
        timeout_sec: float = 8.0,
    ) -> LLMResult: ...
