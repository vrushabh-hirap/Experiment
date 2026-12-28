from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.actions.registry import ActionSpec
from app.db.models import NPC, NPCState, Relationship
from app.memory.retrieval import ScoredMemory

PROMPT_VERSION = "v1.0"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def format_known_object_lines(objects: dict[str, dict[str, Any]]) -> list[str]:
    """Compact, deterministic object catalog lines for decision/dialogue prompts."""
    lines: list[str] = []
    for oid, obj in objects.items():
        state = obj.get("state") or {}
        line = f"- {oid} ({obj.get('name', oid)}) at {obj.get('place_id') or 'unknown'}"
        stock = state.get("stock")
        if stock:
            line += f" stock={json.dumps(stock, sort_keys=True)}"
        details = {k: v for k, v in state.items() if k != "stock"}
        if details:
            line += f" details={json.dumps(details, sort_keys=True)}"
        affs_raw = obj.get("affordances") or []
        affs: list[str] = []
        for a in affs_raw:
            if isinstance(a, dict):
                verb = str(a.get("verb", "")).strip()
            else:
                verb = str(a).strip()
            if verb:
                affs.append(verb)
        if affs:
            line += f" actions={','.join(affs)}"
        lines.append(line)
    return lines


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
        self._npc_npc_tpl = (PROMPTS_DIR / "npc_npc.txt").read_text(encoding="utf-8")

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
        known_places: list[str] | None = None,
        known_objects: list[str] | None = None,
        beliefs: list[str] | None = None,
        promises: list[str] | None = None,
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
            known_places=known_places,
            known_objects=known_objects,
            beliefs=beliefs,
            promises=promises,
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
        known_places: list[str] | None = None,
        known_objects: list[str] | None = None,
        beliefs: list[str] | None = None,
        promises: list[str] | None = None,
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
            known_places=known_places,
            known_objects=known_objects,
            beliefs=beliefs,
            promises=promises,
        )

    def build_npc_npc_prompt(
        self,
        *,
        a_id: str,
        b_id: str,
        a_name: str,
        b_name: str,
        a_profession: str,
        b_profession: str,
        a_mood: str,
        b_mood: str,
        sim_time_text: str,
        place_name: str,
        place_id: str,
        relationship_note: str,
        beliefs_a: list[str],
        beliefs_b: list[str],
        memories_lines: list[str],
    ) -> BuiltPrompt:
        beliefs_a_text = "\n".join(beliefs_a) if beliefs_a else "- None."
        beliefs_b_text = "\n".join(beliefs_b) if beliefs_b else "- None."
        memories_text = "\n".join(memories_lines) if memories_lines else "- None yet."
        rendered = self._npc_npc_tpl.format(
            a_id=a_id,
            b_id=b_id,
            a_name=a_name,
            b_name=b_name,
            a_profession=a_profession,
            b_profession=b_profession,
            a_mood=a_mood,
            b_mood=b_mood,
            sim_time_text=sim_time_text,
            place_name=place_name,
            place_id=place_id,
            relationship_note=relationship_note,
            beliefs_a=beliefs_a_text,
            beliefs_b=beliefs_b_text,
            memories_block=memories_text,
        )
        system_msg = (
            "You are an NPC conversation simulator. Always output a single valid JSON object "
            "and nothing else."
        )
        return BuiltPrompt(
            system_message=system_msg,
            user_message=rendered,
            estimated_tokens=estimate_tokens(system_msg + "\n" + rendered),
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
        known_places: list[str] | None = None,
        known_objects: list[str] | None = None,
        beliefs: list[str] | None = None,
        promises: list[str] | None = None,
    ) -> BuiltPrompt:
        belief_lines = list(beliefs or []) or ["- None yet."]
        promise_lines = list(promises or []) or ["- None."]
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
        known_p_lines = list(known_places or [])
        known_o_lines = list(known_objects or [])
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
                known_places=", ".join(known_p_lines) if known_p_lines else "none listed",
                known_objects="\n".join(known_o_lines) if known_o_lines else "- none listed",
                observation=obs_text,
                player_message=player_message,
                recent_turns="\n".join(recent_turns[-6:]) if recent_turns else "None.",
                memories_block="\n".join(mem_lines),
                beliefs_block="\n".join(belief_lines),
                promises_block="\n".join(promise_lines),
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
