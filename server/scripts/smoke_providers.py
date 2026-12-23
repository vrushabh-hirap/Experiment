"""Phase 0 smoke test for LLM providers (Groq, Cerebras, OpenRouter, Ollama).

Usage:
    python scripts/smoke_providers.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings

TEST_PROMPT = (
    'Respond with valid JSON only (no markdown fences). '
    'Schema: {"action": "say", "message": "<short greeting>", "reason": "smoke test"}'
)


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


async def test_openai_compatible(
    client: httpx.AsyncClient,
    name: str,
    cfg: dict,
) -> tuple[bool, str]:
    api_key_env = cfg.get("api_key_env")
    api_key = os.getenv(api_key_env, "").strip() if api_key_env else ""
    if api_key_env and not api_key:
        return False, f"SKIPPED ({api_key_env} not set in EXperiment/.env)"

    base_url = cfg["base_url"].rstrip("/")
    model = cfg["model"]
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that replies in JSON only."},
            {"role": "user", "content": TEST_PROMPT},
        ],
        "temperature": 0.2,
        "max_tokens": 120,
    }
    if cfg.get("json_mode"):
        payload["response_format"] = {"type": "json_object"}

    t0 = time.perf_counter()
    try:
        resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
    except Exception as exc:
        return False, f"ERROR ({exc})"

    if resp.status_code != 200:
        return False, f"HTTP {resp.status_code} ({elapsed_ms} ms): {resp.text[:200]}"

    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    cleaned = _strip_fences(content)
    try:
        parsed = json.loads(cleaned)
        valid = isinstance(parsed, dict) and "action" in parsed
    except json.JSONDecodeError:
        valid = False

    return valid, f"OK={valid} | {elapsed_ms} ms | model={model} | reply={cleaned[:160]}"


async def main() -> int:
    settings = get_settings()
    providers = settings.llm_config.get("providers", {})
    targets = ["groq", "gemini", "openrouter", "ollama"]

    print("=== Mohalla Phase 0 Provider Smoke Test ===")
    results: dict[str, bool] = {}

    async with httpx.AsyncClient(timeout=20.0) as client:
        for name in targets:
            cfg = providers.get(name)
            if not cfg:
                print(f"[{name}] NOT CONFIGURED in config/llm.yaml")
                continue
            ok, msg = await test_openai_compatible(client, name, cfg)
            results[name] = ok
            print(f"[{name}] {msg}")

    passed = [k for k, v in results.items() if v]
    print(f"\nSummary: {len(passed)}/{len(results)} providers returned valid JSON.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
