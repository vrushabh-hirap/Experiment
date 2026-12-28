from __future__ import annotations

import json
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.actions.validator import WorldViewForValidation
from app.db.models import Memory, NPC, NPCState, Place, Relationship, SimMeta, WorldObject
from app.memory.store import format_sim_time
from app.sim.schedules import describe_activity, get_active_schedule
from app.world.events import EventBus, event_bus
from app.world.map import TownMap


class WorldService:
    """Authoritative facade over world state, places, objects, and transactions."""

    def __init__(self, town_map: TownMap | None = None, bus: EventBus | None = None) -> None:
        self.map = town_map or TownMap()
        self.bus = bus or event_bus

    def get_sim_min(self, session: Session) -> int:
        row = session.get(SimMeta, "sim_min")
        return int(row.value) if row and row.value is not None else 540

    def advance_sim_min(self, session: Session, delta: int = 1) -> int:
        row = session.get(SimMeta, "sim_min")
        cur = int(row.value) if row and row.value is not None else 540
        nxt = cur + int(delta)
        if row is None:
            session.add(SimMeta(key="sim_min", value=str(nxt)))
        else:
            row.value = str(nxt)
        session.flush()
        return nxt

    def get_clock_state(self, session: Session) -> dict[str, Any]:
        sim_min = self.get_sim_min(session)
        speed_row = session.get(SimMeta, "sim_speed")
        paused_row = session.get(SimMeta, "paused")
        return {
            "sim_min": sim_min,
            "sim_time_text": format_sim_time(sim_min),
            "speed": float(speed_row.value) if speed_row and speed_row.value else 10.0,
            "paused": (paused_row.value or "false").lower() == "true" if paused_row else False,
        }

    def get_objects_dict(self, session: Session) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for obj in session.scalars(select(WorldObject)):
            state = json.loads(obj.state_json or "{}")
            aff_raw = json.loads(obj.affordances_json or "[]")
            verbs = [a["verb"] if isinstance(a, dict) else str(a) for a in aff_raw]
            result[obj.id] = {
                "id": obj.id,
                "name": obj.name,
                "type": obj.type,
                "place_id": obj.place_id,
                "tile_x": obj.tile_x,
                "tile_y": obj.tile_y,
                "state": state,
                "stock": state.get("stock", {}),
                "affordances": verbs,
                "affordances_raw": aff_raw,
                "reserved_by": obj.reserved_by,
                "reserved_until_sim_min": obj.reserved_until_sim_min,
            }
        return result

    def build_validation_view(
        self,
        session: Session,
        npc_id: str,
        state: NPCState,
    ) -> WorldViewForValidation:
        places = {p.id: p.name for p in session.scalars(select(Place))}
        npcs = {n.id: n.name for n in session.scalars(select(NPC))}
        objects = self.get_objects_dict(session)
        inventory = json.loads(state.inventory_json or "{}")

        nearby: set[str] = {"player"}
        for oid, obj in objects.items():
            if obj.get("place_id") == state.place_id:
                nearby.add(oid)
        for other_state in session.scalars(select(NPCState)):
            if other_state.npc_id != npc_id and other_state.place_id == state.place_id:
                nearby.add(other_state.npc_id)

        return WorldViewForValidation(
            npc_id=npc_id,
            place_id=state.place_id,
            inventory=inventory,
            known_places=places,
            known_npcs=npcs,
            known_objects=objects,
            nearby_entities=nearby,
        )

    def resolve_target_tile(
        self,
        session: Session,
        target_id: str,
    ) -> tuple[str | None, int, int] | None:
        obj = session.get(WorldObject, target_id)
        if obj is not None:
            return (obj.place_id, obj.tile_x or 25, obj.tile_y or 8)

        other_state = session.get(NPCState, target_id)
        if other_state is not None:
            return (other_state.place_id, other_state.tile_x or 25, other_state.tile_y or 8)

        place = session.get(Place, target_id)
        if place is not None:
            rect = json.loads(place.rect_json) if place.rect_json else None
            if rect and len(rect) == 4:
                tx = int(rect[0] + rect[2] // 2)
                ty = int(rect[1] + rect[3] // 2)
                return (place.id, tx, ty)
            return (place.id, 25, 13)

        return None

    def derive_continuation_intent(
        self,
        session: Session,
        *,
        state: NPCState,
        action: str,
        object_id: str | None = None,
    ) -> str | None:
        """Infer an obviously required next step when the LLM leaves next_intent empty.

        This guards multi-step item-delivery tasks (pick up a needed item, carry it
        to the place that needs it, hand it over) against an occasional omitted
        ``next_intent``. If the model supplied an intent, callers keep that choice.
        """
        if action not in {"move_to", "inspect", "pick_up"}:
            return None
        objects = self.get_objects_dict(session)
        inventory = json.loads(state.inventory_json or "{}")
        pending = [
            (oid, obj)
            for oid, obj in objects.items()
            if obj.get("place_id")
            and obj.get("state", {}).get("needs_item")
            and not bool(obj.get("state", {}).get("treated", False))
        ]
        if not pending:
            return None

        # 1. Carrying an item an untreated target needs: deliver it.
        for oid, obj in pending:
            needed = obj["state"]["needs_item"]
            if int(inventory.get(needed, 0)) > 0:
                if obj.get("place_id") != state.place_id:
                    return f"move_to {obj['place_id']}"
                return f"give {needed} to {oid}"

        # 2. Just inspected a stocked source: take the item a pending target needs.
        if action == "inspect" and object_id:
            source = objects.get(object_id)
            if source is None:
                return None
            stock = (source.get("state", {}).get("stock") or {})
            for oid, obj in pending:
                needed = obj["state"]["needs_item"]
                if int(stock.get(needed, 0)) > 0 and int(inventory.get(needed, 0)) <= 0:
                    return f"pick_up {needed} from {object_id}"
            return None

        # 3. Just arrived in a place containing a stocked source: inspect it.
        if action == "move_to":
            for oid, source in objects.items():
                if source.get("place_id") != state.place_id:
                    continue
                stock = (source.get("state", {}).get("stock") or {})
                for _target_id, target in pending:
                    needed = target["state"]["needs_item"]
                    if int(stock.get(needed, 0)) > 0 and int(inventory.get(needed, 0)) <= 0:
                        return f"inspect {oid}"
        return None

    def reserve_object(
        self,
        session: Session,
        *,
        object_id: str,
        npc_id: str,
        sim_min: int,
        duration_min: int = 10,
    ) -> tuple[bool, str]:
        """Atomically claim a world object using SQLite BEGIN IMMEDIATE semantics."""
        if session.in_transaction():
            pass
        else:
            session.execute(text("BEGIN IMMEDIATE"))

        obj = session.get(WorldObject, object_id)
        if obj is None:
            return False, f"Object '{object_id}' does not exist."

        if (
            obj.reserved_by is not None
            and obj.reserved_by != npc_id
            and (obj.reserved_until_sim_min is None or obj.reserved_until_sim_min > sim_min)
        ):
            return False, f"'{obj.name}' is currently reserved by {obj.reserved_by}."

        obj.reserved_by = npc_id
        obj.reserved_until_sim_min = sim_min + duration_min
        session.flush()
        return True, f"Reserved {obj.name}."

    def release_object(self, session: Session, *, object_id: str, npc_id: str) -> None:
        obj = session.get(WorldObject, object_id)
        if obj is not None and obj.reserved_by == npc_id:
            obj.reserved_by = None
            obj.reserved_until_sim_min = None
            session.flush()

    def transfer_item_from_object(
        self,
        session: Session,
        *,
        object_id: str,
        npc_id: str,
        item: str,
        qty: int = 1,
        sim_min: int = 540,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Atomically move qty of item from a WorldObject's stock into an NPC's inventory."""
        ok, msg = self.reserve_object(
            session, object_id=object_id, npc_id=npc_id, sim_min=sim_min, duration_min=1
        )
        if not ok:
            return False, msg, None

        obj = session.get(WorldObject, object_id)
        state = session.get(NPCState, npc_id)
        if obj is None or state is None:
            return False, "Object or NPC state missing.", None

        obj_state = json.loads(obj.state_json or "{}")
        stock = dict(obj_state.get("stock", {}))
        available = int(stock.get(item, 0))
        if available < qty:
            self.release_object(session, object_id=object_id, npc_id=npc_id)
            return False, f"{item} is out of stock in {obj.name}.", None

        stock[item] = available - qty
        obj_state["stock"] = stock
        obj.state_json = json.dumps(obj_state)

        inv = json.loads(state.inventory_json or "{}")
        inv[item] = int(inv.get(item, 0)) + qty
        state.inventory_json = json.dumps(inv)
        state.updated_sim_min = sim_min

        self.release_object(session, object_id=object_id, npc_id=npc_id)
        session.flush()
        return True, f"Picked up {qty} {item} from {obj.name}.", obj_state

    def get_snapshot(self, session: Session) -> dict[str, Any]:
        places = [
            {
                "id": p.id,
                "name": p.name,
                "type": p.type,
                "parent_id": p.parent_id,
                "rect": json.loads(p.rect_json) if p.rect_json else None,
                "properties": json.loads(p.properties_json or "{}"),
            }
            for p in session.scalars(select(Place))
        ]
        objects = [
            {
                "id": o.id,
                "name": o.name,
                "type": o.type,
                "place_id": o.place_id,
                "tile_x": o.tile_x,
                "tile_y": o.tile_y,
                "state": json.loads(o.state_json or "{}"),
                "owner_npc_id": o.owner_npc_id,
                "reserved_by": o.reserved_by,
                "reserved_until_sim_min": o.reserved_until_sim_min,
                "affordances": json.loads(o.affordances_json or "[]"),
            }
            for o in session.scalars(select(WorldObject))
        ]
        npcs = [
            {
                "id": n.id,
                "name": n.name,
                "profession": n.profession,
                "age": n.age,
                "home_place_id": n.home_place_id,
                "work_place_id": n.work_place_id,
                "baseline_mood": n.baseline_mood,
            }
            for n in session.scalars(select(NPC))
        ]
        sim_min = self.get_sim_min(session)
        place_names = {p["id"]: p["name"] for p in places}
        npc_states: list[dict[str, Any]] = []
        for s in session.scalars(select(NPCState)):
            px, py = self.map.tile_to_px(s.tile_x or 0, s.tile_y or 0)
            sched = get_active_schedule(session, s.npc_id, sim_min)
            npc_states.append(
                {
                    "npc_id": s.npc_id,
                    "place_id": s.place_id,
                    "place_name": place_names.get(s.place_id),
                    "tile_x": s.tile_x,
                    "tile_y": s.tile_y,
                    "pixel_x": px,
                    "pixel_y": py,
                    "facing": s.facing,
                    "activity": s.activity,
                    "activity_label": describe_activity(
                        s.activity, place_names.get(s.place_id)
                    ),
                    "current_goal": s.current_goal,
                    "current_intent": s.current_intent,
                    "current_action": (
                        json.loads(s.current_action_json)
                        if s.current_action_json
                        else None
                    ),
                    "mood": s.mood,
                    "mood_intensity": s.mood_intensity,
                    "needs": json.loads(s.needs_json or "{}"),
                    "inventory": json.loads(s.inventory_json or "{}"),
                    "is_sleeping": bool(s.is_sleeping),
                    "schedule": (
                        {
                            "activity": sched.activity,
                            "place_id": sched.place_id,
                            "start_min": sched.start_min,
                            "end_min": sched.end_min,
                        }
                        if sched is not None
                        else None
                    ),
                }
            )
        return {
            "clock": self.get_clock_state(session),
            "places": places,
            "objects": objects,
            "npcs": npcs,
            "npc_state": npc_states,
        }

    def get_npc_detail(self, session: Session, npc_id: str) -> dict[str, Any] | None:
        npc = session.get(NPC, npc_id)
        if npc is None:
            return None
        state = session.get(NPCState, npc_id)
        rels = [
            {
                "other_id": r.other_id,
                "trust": r.trust,
                "affection": r.affection,
                "respect": r.respect,
                "familiarity": r.familiarity,
                "notes": r.notes,
            }
            for r in session.scalars(select(Relationship).where(Relationship.npc_id == npc_id))
        ]
        mems = [
            {
                "id": m.id,
                "type": m.type,
                "sim_min": m.sim_min,
                "sim_time_text": m.sim_time_text,
                "text": m.text,
                "importance": m.importance,
                "emotion": m.emotion,
            }
            for m in session.scalars(
                select(Memory)
                .where(Memory.npc_id == npc_id)
                .order_by(Memory.sim_min.desc(), Memory.id.desc())
                .limit(20)
            )
        ]
        from app.communication.bundle import services_for_session

        services = services_for_session(session)
        knowledge_rows = services.knowledge.as_dicts(session, npc_id)
        promise_rows = services.promises.as_dicts(session, npc_id)
        return {
            "profile": {
                "id": npc.id,
                "name": npc.name,
                "profession": npc.profession,
                "age": npc.age,
                "background": npc.background,
                "traits": json.loads(npc.traits_json or "{}"),
                "values": json.loads(npc.values_json or "[]"),
                "fears": json.loads(npc.fears_json or "[]"),
                "speech_style": npc.speech_style,
                "long_term_goals": json.loads(npc.long_term_goals_json or "[]"),
                "home_place_id": npc.home_place_id,
                "work_place_id": npc.work_place_id,
                "baseline_mood": npc.baseline_mood,
            },
            "state": {
                "place_id": state.place_id,
                "tile_x": state.tile_x,
                "tile_y": state.tile_y,
                "activity": state.activity,
                "current_goal": state.current_goal,
                "current_intent": state.current_intent,
                "mood": state.mood,
                "mood_intensity": state.mood_intensity,
                "needs": json.loads(state.needs_json or "{}"),
                "inventory": json.loads(state.inventory_json or "{}"),
            } if state else None,
            "relationships": rels,
            "recent_memories": mems,
            "knowledge": knowledge_rows,
            "promises": promise_rows,
        }


world_service = WorldService()
