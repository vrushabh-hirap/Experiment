from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any


@dataclass
class CommConfig:
    """Feature flags and tunables for Phase 4 communication/knowledge features."""

    enabled: bool = True
    persistent_memory: bool = True
    use_llm: bool = True
    llm_for_small_talk: bool = False
    social_threshold: float = 0.80
    pair_cooldown_min: int = 180
    npc_cooldown_min: int = 20
    max_active_pair_per_tick: int = 2
    max_exchange_turns: int = 6
    default_promise_due_min: int = 480
    hearsay_decay: float = 0.85
    hearsay_min_confidence: float = 0.20
    max_hops: int = 5
    meeting_radius_tiles: float = 8.0
    beliefs_prompt_limit: int = 8

    @classmethod
    def from_settings(cls, overrides: dict[str, Any] | None = None) -> "CommConfig":
        cfg: dict[str, Any] = {}
        try:
            from app.config import get_settings

            cfg = dict(get_settings().simulation_config.get("communication", {}) or {})
        except Exception:
            cfg = {}
        if overrides:
            cfg.update({k: v for k, v in overrides.items() if v is not None})
        allowed = {f.name for f in fields(cls)}
        clean = {k: v for k, v in cfg.items() if k in allowed}
        return cls(**clean)

    def with_overrides(self, overrides: dict[str, Any] | None = None) -> "CommConfig":
        if not overrides:
            return self
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data.update({k: v for k, v in overrides.items() if k in data and v is not None})
        return CommConfig(**data)
