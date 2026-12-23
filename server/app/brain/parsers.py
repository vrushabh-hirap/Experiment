from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


def strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    # Extract first {...} block if model added surrounding prose
    if not text.startswith("{"):
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            text = match.group(0)
    return text


def parse_model_json(raw: str, schema_cls: type[T]) -> tuple[T | None, bool, bool, str | None]:
    """Returns (parsed_obj, parse_ok, schema_ok, error_message)."""
    cleaned = strip_json_fences(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, False, False, f"Invalid JSON: {exc}"

    if not isinstance(data, dict):
        return None, True, False, "JSON root must be an object."

    try:
        obj = schema_cls.model_validate(data)
        return obj, True, True, None
    except ValidationError as exc:
        return None, True, False, f"Schema error: {exc.errors()[0].get('msg', str(exc))}"
