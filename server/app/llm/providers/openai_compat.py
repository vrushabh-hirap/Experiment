from __future__ import annotations

import os
import time

import httpx

from app.llm.providers.base import LLMResult, ProviderError


class OpenAICompatProvider:
    """Async OpenAI-compatible chat/completions client (Groq, Gemini, OpenRouter, Ollama)."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        tier: int,
        api_key_env: str | None = None,
        json_mode: bool = True,
        reasoning_effort: str | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.tier = tier
        self.api_key_env = api_key_env
        self.default_json_mode = json_mode
        self.reasoning_effort = reasoning_effort

    def is_configured(self) -> bool:
        if not self.api_key_env:
            return True
        return bool(os.getenv(self.api_key_env, "").strip())

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 600,
        temperature: float = 0.3,
        json_mode: bool = True,
        timeout_sec: float = 8.0,
    ) -> LLMResult:
        api_key = os.getenv(self.api_key_env, "").strip() if self.api_key_env else ""
        if self.api_key_env and not api_key:
            raise ProviderError(f"Missing API key env {self.api_key_env}", status_code=401)

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode and self.default_json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise ProviderError(f"Timeout calling {self.name}: {exc}", status_code=504, retry_after_sec=15)
        except httpx.RequestError as exc:
            raise ProviderError(f"Network error calling {self.name}: {exc}", status_code=502, retry_after_sec=15)

        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", "60") or 60)
            raise ProviderError(
                f"Rate limited by {self.name}: {resp.text[:200]}",
                status_code=429,
                retry_after_sec=retry_after,
            )
        if resp.status_code >= 400:
            raise ProviderError(
                f"HTTP {resp.status_code} from {self.name}: {resp.text[:200]}",
                status_code=resp.status_code,
                retry_after_sec=30,
            )

        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens") or max(1, sum(len(m["content"]) for m in messages) // 4))
        completion_tokens = int(usage.get("completion_tokens") or max(1, len(content) // 4))

        return LLMResult(
            content=content,
            provider=self.name,
            model=self.model,
            tier=self.tier,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=elapsed_ms,
        )
