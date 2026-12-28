from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.actions.registry import get_allowed_actions
from app.actions.validator import WorldViewForValidation, validate_action
from app.brain.context_builder import ContextBuilder, format_known_object_lines
from app.communication.bundle import services_for_session
from app.db.models import Event, NPC, NPCState, Place, Relationship, WorldObject
from app.knowledge.facts import extract_fact_keys
from app.knowledge.promises import PromiseService
from app.knowledge.service import KnowledgeService
from app.llm.router import LLMRouter
from app.memory.importance import compute_importance
from app.memory.retrieval import MemoryRetriever
from app.memory.store import MemoryStore, format_sim_time
from app.rules.engine import RuleEngine
from app.schemas.actions import ActionDecision, DialogueResponse
from app.world.events import EventBus

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|greetings|good\s+(morning|afternoon|evening)|howdy)\b",
    re.IGNORECASE,
)


@dataclass
class Phase1WorldAdapter:
    """In-memory + DB adapter for text-only Phase 1 execution."""

    objects: dict[str, dict] = field(
        default_factory=lambda: {
            "medicine_cabinet": {
                "name": "Medicine Cabinet",
                "place_id": "clinic_room_1",
                "affordances": ["open", "inspect"],
                "stock": {"fever_medicine": 1},
            },
            "hospital_supply_machine": {
                "name": "Hospital Supply Machine",
                "place_id": "clinic_lobby",
                "affordances": ["inspect", "use"],
                "stock": {},
                "working": True,
            },
        }
    )

    def build_validation_view(self, session: Session, npc_id: str, state: NPCState) -> WorldViewForValidation:
        places = {p.id: p.name for p in session.scalars(select(Place))}
        npcs = {n.id: n.name for n in session.scalars(select(NPC))}
        inventory = json.loads(state.inventory_json or "{}")
        nearby = {"player"}
        for oid, obj in self.objects.items():
            if obj.get("place_id") == state.place_id:
                nearby.add(oid)
        return WorldViewForValidation(
            npc_id=npc_id,
            place_id=state.place_id,
            inventory=inventory,
            known_places=places,
            known_npcs=npcs,
            known_objects=self.objects,
            nearby_entities=nearby,
        )

    def execute_action(
        self,
        session: Session,
        npc: NPC,
        state: NPCState,
        decision: ActionDecision,
        sim_min: int,
    ) -> str:
        inv = json.loads(state.inventory_json or "{}")
        if decision.action == "move_to" and decision.target:
            target = decision.target
            if target in self.objects:
                state.place_id = self.objects[target]["place_id"]
            else:
                state.place_id = target
            state.activity = "walking"
            obs = f"Moved to {state.place_id}."
        elif decision.action == "inspect":
            obj_id = decision.object or decision.target
            if obj_id and obj_id in self.objects:
                obs = f"Inspected {obj_id}: {json.dumps(self.objects[obj_id].get('stock', {}))}."
            else:
                obs = f"Inspected {obj_id}."
        elif decision.action == "pick_up" and decision.item:
            obj_id = decision.object or "medicine_cabinet"
            if obj_id in self.objects:
                stock = self.objects[obj_id].get("stock", {})
                if stock.get(decision.item, 0) > 0:
                    stock[decision.item] -= 1
                    inv[decision.item] = inv.get(decision.item, 0) + 1
                    state.inventory_json = json.dumps(inv)
                    obs = f"Picked up {decision.item} from {obj_id}."
                else:
                    obs = f"{decision.item} is out of stock in {obj_id}."
            else:
                obs = f"Could not find {obj_id}."
        elif decision.action == "give" and decision.item:
            if inv.get(decision.item, 0) > 0:
                inv[decision.item] -= 1
                if inv[decision.item] <= 0:
                    inv.pop(decision.item, None)
                state.inventory_json = json.dumps(inv)
                obs = f"Gave {decision.item} to {decision.target}."
            else:
                obs = f"Did not have {decision.item} to give."
        elif decision.action == "say":
            obs = f"Said: {decision.message}"
        elif decision.action == "update_goal" and decision.goal:
            state.current_goal = decision.goal
            obs = f"Updated goal to: {decision.goal}"
        elif decision.action == "wait":
            state.activity = "idle"
            obs = f"Waited {decision.duration_min or 5} minutes."
        else:
            obs = f"Performed {decision.action}."

        if decision.next_intent and decision.next_intent.strip():
            state.current_intent = decision.next_intent.strip()
        else:
            state.current_intent = None
        state.updated_sim_min = sim_min

        session.add(
            Event(
                sim_min=sim_min,
                sim_time_text=format_sim_time(sim_min),
                type="action_finished",
                actors_json=json.dumps([npc.id]),
                place_id=state.place_id,
                description=obs,
                payload_json=decision.model_dump_json(),
                result="success",
                importance=0.4,
            )
        )
        session.flush()
        return obs


@dataclass
class ThinkOutput:
    decision: ActionDecision
    observation: str
    used_fallback: bool
    provider: str
    execution_ok: bool = True


@dataclass
class DialogueTurnOutput:
    reply: str
    action_taken: ActionDecision | None
    mood: str
    observation: str | None
    used_fallback: bool
    provider: str
    learned_facts: list[str] = field(default_factory=list)


class NPCBrain:
    def __init__(
        self,
        router: LLMRouter,
        *,
        context_builder: ContextBuilder | None = None,
        memory_store: MemoryStore | None = None,
        retriever: MemoryRetriever | None = None,
        rules: RuleEngine | None = None,
        world_adapter: Phase1WorldAdapter | None = None,
        knowledge: KnowledgeService | None = None,
        promises: PromiseService | None = None,
    ) -> None:
        self.router = router
        self.context_builder = context_builder or ContextBuilder()
        self.memory_store = memory_store or MemoryStore()
        self.retriever = retriever or MemoryRetriever()
        self.rules = rules or RuleEngine()
        self.world = world_adapter or Phase1WorldAdapter()
        self.knowledge = knowledge
        self.promises = promises

    def _knowledge(self, session: Session) -> KnowledgeService:
        if self.knowledge is not None:
            return self.knowledge
        return services_for_session(session).knowledge

    def _promises(self, session: Session) -> PromiseService:
        if self.promises is not None:
            return self.promises
        return services_for_session(session).promises

    def _world_context(
        self,
        session: Session,
        state: NPCState,
    ) -> tuple[list[str], list[str], list[str]]:
        """Return nearby object labels plus canonical places and objects for the prompt."""
        getter = getattr(self.world, "get_objects", None)
        if callable(getter):
            objects: dict[str, dict] = getter(session)
        else:
            objects = getattr(self.world, "objects", {}) or {}

        nearby_objs = [
            f"{oid} ({obj.get('name', oid)})"
            for oid, obj in objects.items()
            if obj.get("place_id") == state.place_id
        ]
        known_objects = format_known_object_lines(objects)
        known_places = [
            f"{p.id} ({p.name})" for p in session.scalars(select(Place))
        ]
        return nearby_objs, known_places, known_objects

    def _fallback_promise_decision(
        self,
        session: Session,
        *,
        npc: NPC,
        state: NPCState,
        world_view: WorldViewForValidation,
    ) -> ActionDecision | None:
        """Deterministic repair step for an open promise when the LLM is unavailable."""
        open_promises = self._promises(session).open_for_npc(session, npc.id)
        if not open_promises:
            return None
        inv = json.loads(state.inventory_json or "{}")
        profession = (npc.profession or "").strip().lower()
        for promise in open_promises:
            if not promise.task_key.startswith("repair:") or not promise.object_id:
                continue
            obj = session.get(WorldObject, promise.object_id)
            if obj is None:
                continue
            obj_state = json.loads(obj.state_json or "{}")
            if bool(obj_state.get("working", False)):
                continue
            aff_meta: dict[str, Any] = {}
            try:
                for aff in json.loads(obj.affordances_json or "[]"):
                    if isinstance(aff, dict) and str(aff.get("verb", "")).lower() == "repair":
                        aff_meta = aff
                        break
            except (TypeError, ValueError, json.JSONDecodeError):
                aff_meta = {}
            required_skill = str(aff_meta.get("skill") or "engineer").strip().lower()
            if required_skill and profession != required_skill:
                continue
            requires_item = str(aff_meta.get("requires_item") or "wrench")
            if int(inv.get(requires_item, 0)) <= 0:
                continue
            if obj.id in world_view.nearby_entities:
                return ActionDecision(
                    action="use_object",
                    object=obj.id,
                    use="repair",
                    reason="Keep my promise and repair the broken object.",
                    next_intent=None,
                )
            return ActionDecision(
                action="move_to",
                target=obj.id,
                reason="Go to the promised repair site.",
                next_intent=f"use_object {obj.id} repair",
            )
        return None

    def _ensure_continuation_intent(
        self,
        session: Session,
        state: NPCState,
        action: ActionDecision,
        used_fallback: bool,
    ) -> None:
        """Fill an omitted next_intent for obvious continuation steps, never overrides LLM text."""
        if used_fallback:
            return
        if action.next_intent and action.next_intent.strip():
            action.next_intent = action.next_intent.strip()
            state.current_intent = action.next_intent
            return
        derive = getattr(self.world, "derive_continuation_intent", None)
        if not callable(derive):
            return
        inferred = derive(
            session,
            state=state,
            action=action.action,
            object_id=action.object or action.target,
        )
        if inferred:
            action.next_intent = inferred
            state.current_intent = inferred

    async def think(
        self,
        session: Session,
        *,
        npc_id: str,
        sim_min: int,
        trigger: str = "decision",
        observation: str = "",
        run_id: str | None = None,
    ) -> ThinkOutput:
        npc = session.get(NPC, npc_id)
        state = session.get(NPCState, npc_id)
        if npc is None or state is None:
            raise ValueError(f"NPC '{npc_id}' not found in database.")

        place = session.get(Place, state.place_id) if state.place_id else None
        location_name = place.name if place else (state.place_id or "Unknown")

        inv = json.loads(state.inventory_json or "{}")
        world_view = self.world.build_validation_view(session, npc_id, state)
        allowed_specs = get_allowed_actions(
            in_dialogue=False,
            has_inventory=any(v > 0 for v in inv.values()),
            has_objects_nearby=True,
        )
        allowed_names = {a.name for a in allowed_specs}

        memories = self.retriever.search(
            session,
            npc_id=npc_id,
            query_text=f"{observation} {state.current_goal or ''} {location_name}",
            current_sim_min=sim_min,
            people=[npc_id],
            k=6,
        )
        relationships = list(
            session.scalars(select(Relationship).where(Relationship.npc_id == npc_id))
        )

        nearby_objs, known_places, known_objects = self._world_context(session, state)
        knowledge = self._knowledge(session)
        promises = self._promises(session)
        beliefs = knowledge.belief_lines(session, npc_id, limit=8)
        promise_lines = promises.prompt_lines(session, npc_id)

        prompt = self.context_builder.build_decision_prompt(
            npc=npc,
            state=state,
            sim_time_text=format_sim_time(sim_min),
            location_name=location_name,
            nearby_people=["player"],
            nearby_objects=nearby_objs,
            observation=observation or trigger,
            memories=memories,
            relationships=relationships,
            allowed_actions=allowed_specs,
            known_places=known_places,
            known_objects=known_objects,
            beliefs=beliefs,
            promises=promise_lines,
        )

        previous_intent = (state.current_intent or "").strip()
        routed = await self.router.generate_structured(
            purpose="decision",
            messages=[
                {"role": "system", "content": prompt.system_message},
                {"role": "user", "content": prompt.user_message},
            ],
            schema_cls=ActionDecision,
            npc_id=npc_id,
            sim_min=sim_min,
            session=session,
            run_id=run_id,
        )

        used_fallback = routed.used_fallback
        decision = routed.parsed
        if decision is None:
            # A transient LLM/provider outage must not strand a promise the NPC
            # is physically able to keep. Fall back to a deterministic repair
            # step for open repair promises (engineer + required tool + broken
            # object), then to a short wait.
            promise_decision = self._fallback_promise_decision(
                session,
                npc=npc,
                state=state,
                world_view=world_view,
            )
            if promise_decision is not None:
                decision = promise_decision
                used_fallback = False
            else:
                decision = ActionDecision(
                    action="wait",
                    duration_min=5,
                    reason="Could not decide; waiting briefly.",
                )
                used_fallback = True

        rejected_error: str | None = None
        val = validate_action(decision, allowed_names, world_view)
        if not val.ok or val.decision is None:
            rejected_error = val.error or "invalid action"
            decision = ActionDecision(
                action="wait",
                duration_min=5,
                reason=f"Action rejected ({rejected_error}); choosing another step.",
            )
            used_fallback = True
        else:
            decision = val.decision

        exec_obs = self.world.execute_action(session, npc, state, decision, sim_min)
        execution_ok = bool(getattr(self.world, "last_execution_ok", True)) and not bool(rejected_error)
        if rejected_error:
            exec_obs = (
                f"Action rejected ({rejected_error}); choosing another step."
            )
            EventBus.record_event(
                session,
                sim_min=sim_min,
                event_type="action_rejected",
                actors=[npc_id],
                place_id=state.place_id,
                description=f"Action rejected: {rejected_error}",
                payload={"decision": decision.model_dump()},
                result="failure",
                importance=0.55,
            )
        if (used_fallback or not execution_ok) and previous_intent:
            # Transient LLM/validation/execution failure must not erase the ongoing
            # task intent; the scheduler can retry or replan from this working memory.
            state.current_intent = previous_intent
        self._ensure_continuation_intent(
            session, state, decision, used_fallback or not execution_ok
        )
        self.memory_store.write(
            session,
            npc_id=npc_id,
            text=f"{decision.action}: {exec_obs}",
            sim_min=sim_min,
            importance=compute_importance("task_completed", goal_relevant=True),
            people=[npc_id],
            location_id=state.place_id,
            emotion=state.mood,
        )
        session.flush()

        return ThinkOutput(
            decision=decision,
            observation=exec_obs,
            used_fallback=used_fallback,
            provider=routed.provider,
            execution_ok=execution_ok,
        )

    async def reply_to_player(
        self,
        session: Session,
        *,
        npc_id: str,
        player_message: str,
        recent_turns: list[str],
        sim_min: int,
        run_id: str | None = None,
        total_timeout_sec: float | None = None,
    ) -> DialogueTurnOutput:
        npc = session.get(NPC, npc_id)
        state = session.get(NPCState, npc_id)
        if npc is None or state is None:
            raise ValueError(f"NPC '{npc_id}' not found in database.")

        place = session.get(Place, state.place_id) if state.place_id else None
        location_name = place.name if place else (state.place_id or "Unknown")

        inv = json.loads(state.inventory_json or "{}")
        world_view = self.world.build_validation_view(session, npc_id, state)
        allowed_specs = get_allowed_actions(
            in_dialogue=True,
            has_inventory=any(v > 0 for v in inv.values()),
            has_objects_nearby=True,
        )
        allowed_names = {a.name for a in allowed_specs}

        memories = self.retriever.search(
            session,
            npc_id=npc_id,
            query_text=player_message,
            current_sim_min=sim_min,
            people=["player"],
            k=6,
        )
        rel = session.get(Relationship, (npc_id, "player"))
        relationships = [rel] if rel is not None else []
        nearby_objs, known_places, known_objects = self._world_context(session, state)
        knowledge = self._knowledge(session)
        promises = self._promises(session)

        # Capture facts the player stated explicitly before rendering the prompt,
        # so this NPC can react to them in the same turn. Player claims are direct
        # testimony (source_type="player"), unlike secondhand hearsay later.
        learned_facts: list[str] = []
        for fact_key in extract_fact_keys(player_message, from_player=True):
            row = knowledge.observe(
                session,
                npc_id=npc_id,
                fact_key=fact_key,
                sim_min=sim_min,
                source_type="player",
            )
            if row is not None and fact_key not in learned_facts:
                learned_facts.append(fact_key)

        beliefs = knowledge.belief_lines(session, npc_id, limit=8)
        promise_lines = promises.prompt_lines(session, npc_id)

        prompt = self.context_builder.build_dialogue_prompt(
            npc=npc,
            state=state,
            sim_time_text=format_sim_time(sim_min),
            location_name=location_name,
            nearby_objects=nearby_objs,
            player_message=player_message,
            recent_turns=recent_turns,
            memories=memories,
            relationships=relationships,
            allowed_actions=allowed_specs,
            known_places=known_places,
            known_objects=known_objects,
            beliefs=beliefs,
            promises=promise_lines,
        )

        routed = await self.router.generate_structured(
            purpose="dialogue",
            messages=[
                {"role": "system", "content": prompt.system_message},
                {"role": "user", "content": prompt.user_message},
            ],
            schema_cls=DialogueResponse,
            npc_id=npc_id,
            sim_min=sim_min,
            session=session,
            run_id=run_id,
            total_timeout_sec=total_timeout_sec,
        )

        if routed.parsed is None:
            reply_text = self._fallback_dialogue_reply(
                session, npc=npc, player_message=player_message, knowledge=knowledge
            )
            chosen_action = None
            new_mood = state.mood
            used_fallback = True
        else:
            reply_text = routed.parsed.reply.strip()
            chosen_action = routed.parsed.action
            new_mood = routed.parsed.mood or state.mood
            used_fallback = routed.used_fallback
            reply_text = self._ensure_belief_greeting(
                session, npc=npc, player_message=player_message, reply=reply_text, knowledge=knowledge
            )

        action_taken: ActionDecision | None = None
        exec_obs: str | None = None
        if chosen_action is not None:
            val = validate_action(chosen_action, allowed_names, world_view)
            if val.ok and val.decision is not None:
                action_taken = val.decision
                exec_obs = self.world.execute_action(session, npc, state, action_taken, sim_min)
                self._ensure_continuation_intent(session, state, action_taken, used_fallback)

        self.memory_store.write(
            session,
            npc_id=npc_id,
            text=f"Player told me: \"{player_message}\". I replied: \"{reply_text}\".",
            sim_min=sim_min,
            importance=compute_importance("player_fact", involves_player=True, goal_relevant=True),
            people=[npc_id, "player"],
            location_id=state.place_id,
            emotion=new_mood,
        )
        self.rules.update_relationship(
            session,
            npc_id=npc_id,
            other_id="player",
            sim_min=sim_min,
            trust_delta=0.02,
            affection_delta=0.02,
            familiarity_delta=0.05,
        )
        self.rules.update_mood(
            session,
            state=state,
            new_mood=new_mood,
            sim_min=sim_min,
        )
        session.flush()

        return DialogueTurnOutput(
            reply=reply_text,
            action_taken=action_taken,
            mood=state.mood,
            observation=exec_obs,
            used_fallback=used_fallback,
            provider=routed.provider,
            learned_facts=learned_facts,
        )

    @staticmethod
    def _is_greeting(text: str) -> bool:
        return bool(_GREETING_RE.search(text or ""))

    def _fallback_dialogue_reply(
        self,
        session: Session,
        *,
        npc: NPC,
        player_message: str,
        knowledge: KnowledgeService,
    ) -> str:
        greeting = self._is_greeting(player_message)
        if knowledge.knows(session, npc.id, "player:is_engineer") is not None:
            if (npc.profession or "").strip().lower() == "engineer":
                return (
                    "Hello! I heard you're an engineer too — good to meet a fellow engineer. "
                    "What can I help you with?"
                )
            if greeting or not player_message.strip():
                return (
                    f"Hello! Good to see you, our town engineer. "
                    f"I'm {npc.name}; what can I do for you?"
                )
            return "I heard you're our town engineer. Good to have you here."
        if knowledge.knows(session, npc.id, "machine:hospital_supply_machine:broken") is not None:
            return (
                "The hospital supply machine is broken, and we still need an engineer to repair it. "
                "Could you help?"
            )
        return "I hear you. Let me take a moment to check on things here."

    def _ensure_belief_greeting(
        self,
        session: Session,
        *,
        npc: NPC,
        player_message: str,
        reply: str,
        knowledge: KnowledgeService,
    ) -> str:
        """Make sure a greeting acknowledges secondhand player facts when known."""
        if not self._is_greeting(player_message):
            return reply
        if knowledge.knows(session, npc.id, "player:is_engineer") is None:
            return reply
        if "engineer" in reply.lower():
            return reply
        if (npc.profession or "").strip().lower() == "engineer":
            return f"{reply} By the way, I heard you're an engineer too — good to meet a fellow engineer."
        return f"{reply} By the way, I heard you're our town engineer — good to have you here."
