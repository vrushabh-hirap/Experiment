from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from app.actions.registry import ActionSpec
from app.db.models import NPC, NPCState, Relationship
from app.memory.retrieval import ScoredMemory

PROMPT_VERSION = "v1.0"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class BuiltPrompt:
    system_message: str
    user_message: str
    estimated_tokens: int
    prompt_version: str = PROMPT_VERSION


class ContextBuilder:
    def __init__(self, max_prompt_tokens: int = 2000) -> None:
        self.max_prompt_tokens = max_prompt_tokens
        self._decision_tpl = (PROMPTS_DIR / "decision.txt").read_text(encoding="utf-8")
        self._dialogue_tpl = (PROMPTS_DIR / "dialogue.txt").read_text(encoding="utf-8")

    def build_decision_prompt(
        self,
        *,
        npc: NPC,
        state: NPCState,
        sim_time_text: str,
        location_name: str,
        nearby_people: list[str],
        nearby_objects: list[str],
        observation: str,
        memories: list[ScoredMemory],
        relationships: list[Relationship],
        allowed_actions: list[ActionSpec],
    ) -> BuiltPrompt:
        return self._assemble(
            template=self._decision_tpl,
            npc=npc,
            state=state,
            sim_time_text=sim_time_text,
            location_name=location_name,
            nearby_people=nearby_people,
            nearby_objects=nearby_objects,
            observation=observation,
            memories=memories,
            relationships=relationships,
            allowed_actions=allowed_actions,
            player_message="",
            recent_turns=[],
        )

    def build_dialogue_prompt(
        self,
        *,
        npc: NPC,
        state: NPCState,
        sim_time_text: str,
        location_name: str,
        nearby_objects: list[str],
        player_message: str,
        recent_turns: list[str],
        memories: list[ScoredMemory],
        relationships: list[Relationship],
        allowed_actions: list[ActionSpec],
    ) -> BuiltPrompt:
        return self._assemble(
            template=self._dialogue_tpl,
            npc=npc,
            state=state,
            sim_time_text=sim_time_text,
            location_name=location_name,
            nearby_people=["player"],
            nearby_objects=nearby_objects,
            observation="",
            memories=memories,
            relationships=relationships,
            allowed_actions=allowed_actions,
            player_message=player_message,
            recent_turns=recent_turns,
        )

    def _assemble(
        self,
        *,
        template: str,
        npc: NPC,
        state: NPCState,
        sim_time_text: str,
        location_name: str,
        nearby_people: list[str],
        nearby_objects: list[str],
        observation: str,
        memories: list[ScoredMemory],
        relationships: list[Relationship],
        allowed_actions: list[ActionSpec],
        player_message: str,
        recent_turns: list[str],
    ) -> BuiltPrompt:
        mem_lines = [
            f"- {m.memory.sim_time_text}: {m.memory.text}" for m in memories
        ] or ["- None yet."]

        rel_lines = [
            f"- {r.other_id}: trust={r.trust:.2f}, affection={r.affection:.2f}, "
            f"respect={r.respect:.2f}, familiarity={r.familiarity:.2f}"
            + (f" ({r.notes})" if r.notes else "")
            for r in relationships
        ] or ["- No established relationships yet."]

        act_lines = [
            f"- {a.name}({a.params}): {a.description}" for a in allowed_actions
        ]

        nearby_p = list(nearby_people)
        nearby_o = list(nearby_objects)
        obs_text = observation or "None."

        def _render() -> str:
            return template.format(
                name=npc.name,
                profession=npc.profession,
                age=npc.age or "unknown",
                background=npc.background or "",
                traits=npc.traits_json,
                values=", ".join(json.loads(npc.values_json or "[]")),
                fears=", ".join(json.loads(npc.fears_json or "[]")),
                speech_style=npc.speech_style or "natural",
                mood=state.mood,
                mood_intensity=f"{state.mood_intensity:.2f}",
                long_term_goals=", ".join(json.loads(npc.long_term_goals_json or "[]")),
                current_goal=state.current_goal or "none",
                current_intent=state.current_intent or "none",
                needs=state.needs_json,
                inventory=state.inventory_json,
                sim_time_text=sim_time_text,
                location_name=location_name,
                place_id=state.place_id or "unknown",
                nearby_people=", ".join(nearby_p) if nearby_p else "none",
                nearby_objects=", ".join(nearby_o) if nearby_o else "none",
                observation=obs_text,
                player_message=player_message,
                recent_turns="\n".join(recent_turns[-6:]) if recent_turns else "None.",
                memories_block="\n".join(mem_lines),
                relationships_block="\n".join(rel_lines),
                actions_block="\n".join(act_lines),
            )

        rendered = _render()
        # Trim lowest-priority blocks if over token budget: memories -> nearby -> observation
        while estimate_tokens(rendered) > self.max_prompt_tokens and len(mem_lines) > 2:
            mem_lines.pop()
            rendered = _render()
        while estimate_tokens(rendered) > self.max_prompt_tokens and len(nearby_o) > 2:
            nearby_o.pop()
            rendered = _render()
        if estimate_tokens(rendered) > self.max_prompt_tokens and len(obs_text) > 120:
            obs_text = obs_text[:117] + "..."
            rendered = _render()

        system_msg = (
            "You are an autonomous NPC simulation brain. Always output a single valid JSON object "
            "and nothing else."
        )
        return BuiltPrompt(
            system_message=system_msg,
            user_message=rendered,
            estimated_tokens=estimate_tokens(system_msg + "\n" + rendered),
        )
