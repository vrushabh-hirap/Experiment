from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FactSpec:
    """Canonical fact metadata plus text extraction patterns."""

    key: str
    description: str
    category: str = "general"
    confidence: float = 0.95
    patterns: tuple[str, ...] = ()
    player_only: bool = False


FACTS: dict[str, FactSpec] = {
    "machine:hospital_supply_machine:broken": FactSpec(
        key="machine:hospital_supply_machine:broken",
        description="The Hospital Supply Machine is broken and needs repair.",
        category="problem",
        confidence=0.95,
        patterns=(
            r"hospital\s+supply\s+machine.{0,40}\b(broken|not\s+working|out\s+of\s+order|down)\b",
            r"\b(broken|repair|fix)\b.{0,40}hospital\s+supply\s+machine",
        ),
    ),
    "machine:hospital_supply_machine:repaired": FactSpec(
        key="machine:hospital_supply_machine:repaired",
        description="The Hospital Supply Machine has been repaired and is working again.",
        category="problem",
        confidence=0.95,
        patterns=(
            r"hospital\s+supply\s+machine.{0,40}\b(working|repaired|fixed)\b",
            r"\b(repaired|fixed)\b.{0,40}hospital\s+supply\s+machine",
        ),
    ),
    "problem:clinic_medicine_low": FactSpec(
        key="problem:clinic_medicine_low",
        description="The clinic medicine cabinet is low on fever medicine.",
        category="problem",
        confidence=0.9,
        patterns=(
            r"(medicine\s+cabinet|fever\s+medicine).{0,40}\b(low|empty|out\s+of\s+stock|run\s+out)\b",
        ),
    ),
    "player:is_engineer": FactSpec(
        key="player:is_engineer",
        description="The player says they are an engineer.",
        category="player",
        confidence=0.95,
        patterns=(
            r"\b(i\s+am|i'm|im)\s+(an?\s+)?engineer\b",
            r"\bthe\s+player\s+is\s+(an?\s+)?engineer\b",
        ),
        player_only=True,
    ),
    "npc:leo:engineer": FactSpec(
        key="npc:leo:engineer",
        description="Leo is Amberbrook's engineer; he repairs workshop machinery and town equipment.",
        category="npc",
        confidence=0.95,
        patterns=(r"\bleo\b.{0,30}\bengineer\b",),
    ),
    "npc:doctor_01:doctor": FactSpec(
        key="npc:doctor_01:doctor",
        description="Dr. Nora is Amberbrook's town doctor.",
        category="npc",
        confidence=0.95,
        patterns=(r"\b(dr\.?\s+nora|doctor_01)\b.{0,30}\bdoctor\b",),
    ),
}


def get_fact_spec(fact_key: str) -> FactSpec:
    spec = FACTS.get(fact_key)
    if spec is not None:
        return spec
    human = fact_key.replace(":", " ").replace("_", " ").strip() or fact_key
    return FactSpec(key=fact_key, description=f"{human}.", category="general")


def extract_fact_keys(text: str, *, from_player: bool = False) -> list[str]:
    """Extract canonical fact keys mentioned in free text.

    Player identity claims ("I am an engineer") are only extracted when the text
    came from the player, so an NPC saying "I am an engineer" cannot forge that
    fact for themselves.
    """

    if not text:
        return []
    found: list[str] = []
    lowered = text.lower()
    for key, spec in FACTS.items():
        for pattern in spec.patterns:
            # Third-person player claims ("the player is an engineer") may be
            # repeated by NPCs, but first-person claims ("I am an engineer")
            # only count when the player actually said them.
            if spec.player_only and not from_player and not pattern.startswith(r"\bthe\s+player"):
                continue
            if re.search(pattern, lowered):
                found.append(key)
                break
    return found
