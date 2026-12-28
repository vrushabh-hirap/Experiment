from __future__ import annotations

import json
from dataclasses import dataclass

from app.config import get_settings
from app.db.models import NPCState


def _clamp01(v: float) -> float:
    return round(max(0.0, min(1.0, v)), 4)


@dataclass(frozen=True)
class NeedRecommendation:
    need: str
    activity: str
    goal: str
    urgency: float


class NeedsEngine:
    """Deterministic Tier 0 needs decay & utility AI recommendations."""

    def __init__(self) -> None:
        cfg = get_settings().simulation_config.get("needs", {})
        self.energy_decay_per_hour = float(cfg.get("energy_decay_per_hour", 0.04))
        self.hunger_rise_per_hour = float(cfg.get("hunger_rise_per_hour", 0.04))
        self.social_decay_per_hour = float(cfg.get("social_decay_per_hour", 0.03))
        self.energy_low = float(cfg.get("energy_low_threshold", 0.25))
        self.hunger_high = float(cfg.get("hunger_high_threshold", 0.70))
        self.social_low = float(cfg.get("social_low_threshold", 0.25))

    def step(self, state: NPCState, delta_min: float) -> dict[str, float]:
        hours = max(0.0, delta_min / 60.0)
        needs = json.loads(state.needs_json or "{}")
        energy = float(needs.get("energy", 0.8))
        hunger = float(needs.get("hunger", 0.2))
        social = float(needs.get("social", 0.6))

        if state.is_sleeping or state.activity == "sleep":
            energy = _clamp01(energy + 0.14 * hours)
            hunger = _clamp01(hunger + 0.015 * hours)
        else:
            energy = _clamp01(energy - self.energy_decay_per_hour * hours)
            hunger = _clamp01(hunger + self.hunger_rise_per_hour * hours)
            social = _clamp01(social - self.social_decay_per_hour * hours)

        if state.activity == "eat":
            hunger = _clamp01(hunger - 0.50 * hours)
        elif state.activity in {"socialise", "talking"}:
            social = _clamp01(social + 0.30 * hours)

        needs["energy"] = energy
        needs["hunger"] = hunger
        needs["social"] = social
        state.needs_json = json.dumps(needs)
        return needs

    def pick_urgent_need(self, needs: dict[str, float]) -> NeedRecommendation | None:
        energy = float(needs.get("energy", 0.8))
        hunger = float(needs.get("hunger", 0.2))
        social = float(needs.get("social", 0.6))

        recs: list[NeedRecommendation] = []
        if energy < self.energy_low:
            recs.append(NeedRecommendation("energy", "sleep", "rest at home to recover energy", 1.0 - energy))
        if hunger > self.hunger_high:
            recs.append(NeedRecommendation("hunger", "eat", "eat a meal to recover hunger", hunger))
        if social < self.social_low:
            recs.append(NeedRecommendation("social", "socialise", "chat with a neighbour", 1.0 - social))
        if not recs:
            return None
        recs.sort(key=lambda r: r.urgency, reverse=True)
        return recs[0]
