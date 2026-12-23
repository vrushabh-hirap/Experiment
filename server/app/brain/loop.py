from __future__ import annotations

import json
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.actions.registry import get_allowed_actions
from app.actions.validator import WorldViewForValidation, validate_action
from app.brain.context_builder import ContextBuilder
from app.db.models import Event, NPC, NPCState, Place, Relationship
from app.llm.router import LLMRouter
from app.memory.importance import compute_importance
from app.memory.retrieval import MemoryRetriever
from app.memory.store import MemoryStore, format_sim_time
from app.rules.engine import RuleEngine
from app.schemas.actions import ActionDecision, DialogueResponse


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

        if decision.next_intent:
            state.current_intent = decision.next_intent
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


@dataclass
class DialogueTurnOutput:
    reply: str
    action_taken: ActionDecision | None
    mood: str
    observation: str | None
    used_fallback: bool
    provider: str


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
    ) -> None:
        self.router = router
        self.context_builder = context_builder or ContextBuilder()
        self.memory_store = memory_store or MemoryStore()
        self.retriever = retriever or MemoryRetriever()
        self.rules = rules or RuleEngine()
        self.world = world_adapter or Phase1WorldAdapter()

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

        nearby_objs = [
            f"{oid} ({obj['name']})"
            for oid, obj in self.world.objects.items()
            if obj.get("place_id") == state.place_id
        ]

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
        )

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

        decision = routed.parsed or ActionDecision(
            action="wait",
            duration_min=5,
            reason="Could not decide; waiting briefly.",
        )
        used_fallback = routed.used_fallback

        val = validate_action(decision, allowed_names, world_view)
        if not val.ok or val.decision is None:
            decision = ActionDecision(
                action="wait",
                duration_min=5,
                reason=f"Action rejected ({val.error}); pausing to reassess.",
            )
            used_fallback = True
        else:
            decision = val.decision

        exec_obs = self.world.execute_action(session, npc, state, decision, sim_min)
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
        nearby_objs = [f"{oid} ({obj['name']})" for oid, obj in self.world.objects.items()]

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
            reply_text = "I hear you. Let me take a moment to check on things here."
            chosen_action = None
            new_mood = state.mood
            used_fallback = True
        else:
            reply_text = routed.parsed.reply.strip()
            chosen_action = routed.parsed.action
            new_mood = routed.parsed.mood or state.mood
            used_fallback = routed.used_fallback

        action_taken: ActionDecision | None = None
        exec_obs: str | None = None
        if chosen_action is not None:
            val = validate_action(chosen_action, allowed_names, world_view)
            if val.ok and val.decision is not None:
                action_taken = val.decision
                exec_obs = self.world.execute_action(session, npc, state, action_taken, sim_min)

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
        )
