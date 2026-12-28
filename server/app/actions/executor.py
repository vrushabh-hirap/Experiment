from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.communication.bundle import services_for_session
from app.db.models import NPC, NPCState, Place, WorldObject
from app.schemas.actions import ActionDecision
from app.sim.schedules import describe_activity
from app.world.events import EventBus
from app.world.state import WorldService


@dataclass
class ExecutionOutcome:
    ok: bool
    observation: str
    broadcasts: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


class ActionExecutor:
    """Executes validated ActionDecisions against the SQLite-backed WorldService."""

    def __init__(self, world: WorldService) -> None:
        self.world = world

    def execute(
        self,
        session: Session,
        *,
        npc: NPC,
        state: NPCState,
        decision: ActionDecision,
        sim_min: int,
        run_id: str | None = None,
    ) -> ExecutionOutcome:
        broadcasts: list[tuple[str, dict[str, Any]]] = []
        ok = True
        obs = ""
        # A new action replaces any previous movement plan; move_to repopulates it below.
        state.current_action_json = None

        if decision.action == "move_to" and decision.target:
            resolved = self.world.resolve_target_tile(session, decision.target)
            if resolved is None:
                ok = False
                obs = f"Could not find destination '{decision.target}'."
            else:
                dest_place, gx, gy = resolved
                sx, sy = state.tile_x or 25, state.tile_y or 8
                plan = self.world.map.find_path((sx, sy), (gx, gy))
                if plan is None:
                    ok = False
                    obs = f"No reachable path to '{decision.target}'."
                else:
                    dest_x, dest_y = plan.waypoints[-1]
                    state.place_id = dest_place
                    state.tile_x = dest_x
                    state.tile_y = dest_y
                    state.activity = "walking"
                    dest_place_row = session.get(Place, dest_place)
                    dest_place_name = dest_place_row.name if dest_place_row else dest_place
                    plan_dict = {
                        "target": decision.target,
                        "place_id": dest_place,
                        "place_name": dest_place_name,
                        "tile_x": dest_x,
                        "tile_y": dest_y,
                        "waypoints": plan.to_pixel_waypoints(),
                        "distance_tiles": plan.distance_tiles,
                        "eta_sim_min": plan.eta_sim_min,
                        "started_sim_min": sim_min,
                        "ends_sim_min": sim_min + max(1, int(plan.eta_sim_min + 0.999)),
                        "activity": "walking",
                        "activity_label": describe_activity("walking", dest_place_name),
                    }
                    state.current_action_json = json.dumps(plan_dict)
                    broadcasts.append(
                        ("npc_action", {"npc_id": npc.id, "action": "move_to", "plan": plan_dict})
                    )
                    obs = (
                        f"Walked to {dest_place} ({dest_x},{dest_y}) "
                        f"in {plan.eta_sim_min:.1f} sim-min ({plan.distance_tiles:.1f} tiles)."
                    )

        elif decision.action == "inspect":
            target_id = decision.object or decision.target
            obj = session.get(WorldObject, target_id) if target_id else None
            if obj is not None:
                obj_state = json.loads(obj.state_json or "{}")
                obs = f"Inspected {obj.id} ({obj.name}): {json.dumps(obj_state)}."
                # Direct observation: a broken machine becomes a known fact.
                if obj_state.get("working") is False:
                    services = services_for_session(session)
                    services.knowledge.observe(
                        session,
                        npc_id=npc.id,
                        fact_key=f"machine:{obj.id}:broken",
                        sim_min=sim_min,
                        description=f"The {obj.name} is broken and needs repair.",
                    )
            else:
                obs = f"Inspected {target_id}: nothing unusual noticed."

        elif decision.action == "use_object":
            obj_id = decision.object or decision.target
            verb = (decision.use or "use").lower()
            obj = session.get(WorldObject, obj_id) if obj_id else None
            if obj is None:
                ok = False
                obs = f"Object '{obj_id}' not found."
            else:
                aff_meta: dict[str, Any] = {}
                try:
                    for aff in json.loads(obj.affordances_json or "[]"):
                        if isinstance(aff, dict) and str(aff.get("verb", "")).lower() == verb:
                            aff_meta = aff
                            break
                except (TypeError, ValueError, json.JSONDecodeError):
                    aff_meta = {}
                reserve_min = 2
                if verb == "repair":
                    reserve_min = int(aff_meta.get("duration_min") or 30)
                claimed, claim_msg = self.world.reserve_object(
                    session,
                    object_id=obj.id,
                    npc_id=npc.id,
                    sim_min=sim_min,
                    duration_min=reserve_min,
                )
                if not claimed:
                    ok = False
                    obs = claim_msg
                else:
                    keep_reservation = False
                    obj_state = json.loads(obj.state_json or "{}")
                    if verb == "open":
                        obj_state["open"] = True
                    elif verb == "treat":
                        inv = json.loads(state.inventory_json or "{}")
                        needed = obj_state.get("needs_item")
                        if needed and inv.get(needed, 0) > 0:
                            inv[needed] -= 1
                            if inv[needed] <= 0:
                                inv.pop(needed, None)
                            state.inventory_json = json.dumps(inv)
                            obj_state["treated"] = True
                            obs = f"Treated {obj.name} with {needed}."
                        else:
                            ok = False
                            obs = f"Cannot treat {obj.name}: missing {needed}."
                    elif verb == "repair":
                        inv = json.loads(state.inventory_json or "{}")
                        requires_item = aff_meta.get("requires_item") or "wrench"
                        required_skill = str(aff_meta.get("skill") or "engineer").lower()
                        npc_skill = (npc.profession or "").strip().lower()
                        if required_skill and npc_skill != required_skill:
                            ok = False
                            obs = (
                                f"Cannot repair {obj.name}: requires {required_skill} skill "
                                f"(your profession is {npc.profession})."
                            )
                        elif requires_item and int(inv.get(requires_item, 0)) <= 0:
                            ok = False
                            obs = f"Cannot repair {obj.name}: missing {requires_item}."
                        elif bool(obj_state.get("working", False)):
                            ok = False
                            obs = f"{obj.name} is already working; no repair needed."
                        else:
                            obj_state["working"] = True
                            obj_state["repaired_at_sim_min"] = sim_min
                            obs = f"Repaired {obj.name}; it is working again."
                            keep_reservation = True
                    elif verb == "cook":
                        stock = dict(obj_state.get("stock", {}))
                        if int(stock.get("apples", 0)) <= 0:
                            ok = False
                            obs = f"Cannot cook at {obj.name}: out of apples."
                        else:
                            stock["apples"] = int(stock["apples"]) - 1
                            stock["scones"] = int(stock.get("scones", 0)) + 2
                            obj_state["stock"] = stock
                            obs = f"Baked 2 fresh scones at {obj.name}."
                    elif verb == "harvest":
                        if obj_state.get("stage") != "ready":
                            ok = False
                            obs = f"{obj.name} is still growing and not ready to harvest."
                        else:
                            stock = dict(obj_state.get("stock", {}))
                            stock["apples"] = int(stock.get("apples", 0)) + 3
                            obj_state["stock"] = stock
                            obj_state["stage"] = "growing"
                            obj_state["growth_min"] = 0
                            obs = f"Harvested 3 apples from {obj.name}."
                    elif verb == "post_note":
                        obj_state["notes_count"] = int(obj_state.get("notes_count", 0)) + 1
                        obj_state["latest_headline"] = f"Update posted by {npc.name}"
                        obs = f"Posted a community update on {obj.name}."
                    elif verb == "order_stock":
                        # Market counter replenishes clinic supplies. New orders land in
                        # the medicine cabinet so the doctor can restock and treat patients.
                        target_id = "medicine_cabinet"
                        order_item = (decision.item or "fever_medicine").strip()
                        order_qty = 5
                        if obj.id == "market_counter":
                            pass
                        elif obj_state.get("order_target"):
                            target_id = str(obj_state["order_target"])
                        target_obj = session.get(WorldObject, target_id)
                        if target_obj is None:
                            ok = False
                            obs = f"Cannot order stock: {target_id} not found."
                        else:
                            target_state = json.loads(target_obj.state_json or "{}")
                            target_stock = dict(target_state.get("stock", {}))
                            target_stock[order_item] = int(target_stock.get(order_item, 0)) + order_qty
                            target_state["stock"] = target_stock
                            target_obj.state_json = json.dumps(target_state)
                            obj_state["last_order"] = {
                                "target_object": target_id,
                                "item": order_item,
                                "quantity": order_qty,
                                "at_sim_min": sim_min,
                            }
                            obs = (
                                f"Ordered {order_qty} {order_item} from {obj.name}; "
                                f"{target_obj.name} restocked to {target_stock[order_item]}."
                            )
                            broadcasts.append(
                                (
                                    "object_state",
                                    {
                                        "object_id": target_obj.id,
                                        "state": target_state,
                                        "place_id": target_obj.place_id,
                                    },
                                )
                            )
                    obj.state_json = json.dumps(obj_state)
                    if ok and keep_reservation:
                        # Repair holds the object for the full repair duration;
                        # the reservation expires naturally at reserved_until_sim_min.
                        pass
                    else:
                        self.world.release_object(session, object_id=obj.id, npc_id=npc.id)
                    if not obs:
                        obs = f"Used {obj.name} ({verb}). State: {json.dumps(obj_state)}."
                    broadcasts.append(
                        ("object_state", {"object_id": obj.id, "state": obj_state, "place_id": obj.place_id})
                    )
                    if ok and verb == "repair":
                        services = services_for_session(session)
                        services.knowledge.observe(
                            session,
                            npc_id=npc.id,
                            fact_key=f"machine:{obj.id}:repaired",
                            sim_min=sim_min,
                            description=f"The {obj.name} has been repaired and is working again.",
                        )
                        repair_ev = EventBus.record_event(
                            session,
                            sim_min=sim_min,
                            event_type="object_repaired",
                            actors=[npc.id],
                            place_id=obj.place_id,
                            description=f"{npc.name} repaired {obj.name}; it is working again.",
                            payload={"object_id": obj.id, "repaired_by": npc.id},
                            importance=0.6,
                            run_id=run_id,
                        )
                        session.flush()
                        services.promises.on_object_repaired(
                            session,
                            object_id=obj.id,
                            sim_min=sim_min,
                            actor_id=npc.id,
                            event_id=repair_ev.id,
                        )

        elif decision.action == "pick_up" and decision.item:
            obj_id = decision.object or "medicine_cabinet"
            ok, obs, new_state = self.world.transfer_item_from_object(
                session,
                object_id=obj_id,
                npc_id=npc.id,
                item=decision.item,
                qty=1,
                sim_min=sim_min,
            )
            if ok and new_state is not None:
                obj = session.get(WorldObject, obj_id)
                broadcasts.append(
                    ("object_state", {"object_id": obj_id, "state": new_state, "place_id": obj.place_id if obj else None})
                )
                broadcasts.append(
                    ("event_fx", {"type": "item_transfer", "item": decision.item, "to": npc.id, "from": obj_id})
                )

        elif decision.action == "give" and decision.item:
            inv = json.loads(state.inventory_json or "{}")
            if inv.get(decision.item, 0) <= 0:
                ok = False
                obs = f"You do not have '{decision.item}' in your inventory."
            else:
                inv[decision.item] -= 1
                if inv[decision.item] <= 0:
                    inv.pop(decision.item, None)
                state.inventory_json = json.dumps(inv)

                target = decision.target or ""
                target_obj = session.get(WorldObject, target)
                # Also allow giving directly to clinic_room_2 to treat the patient bed inside it
                if target_obj is None and target == "clinic_room_2":
                    target_obj = session.get(WorldObject, "room_2_patient_bed")

                if target_obj is not None:
                    obj_state = json.loads(target_obj.state_json or "{}")
                    if obj_state.get("needs_item") == decision.item:
                        obj_state["treated"] = True
                    target_obj.state_json = json.dumps(obj_state)
                    broadcasts.append(
                        ("object_state", {"object_id": target_obj.id, "state": obj_state, "place_id": target_obj.place_id})
                    )
                    obs = f"Gave {decision.item} to {target_obj.name}; patient treated."
                else:
                    other_state = session.get(NPCState, target)
                    if other_state is not None:
                        other_inv = json.loads(other_state.inventory_json or "{}")
                        other_inv[decision.item] = int(other_inv.get(decision.item, 0)) + 1
                        other_state.inventory_json = json.dumps(other_inv)
                    obs = f"Gave {decision.item} to {target}."

                broadcasts.append(
                    ("event_fx", {"type": "item_transfer", "item": decision.item, "from": npc.id, "to": target})
                )

        elif decision.action == "say":
            msg = decision.message or ""
            obs = f"Said: {msg}"
            broadcasts.append(
                ("npc_said", {"npc_id": npc.id, "text": msg, "place_id": state.place_id, "emotion": state.mood})
            )
            services = services_for_session(session)
            say_ev = EventBus.record_event(
                session,
                sim_min=sim_min,
                event_type="say",
                actors=[npc.id],
                place_id=state.place_id,
                description=f"{npc.name} said at {state.place_id}: \"{msg}\"",
                payload={"speaker_id": npc.id, "message": msg, "place_id": state.place_id},
                importance=0.4,
                run_id=run_id,
            )
            session.flush()
            pending_thinks = services.perception.on_say(
                session,
                speaker_id=npc.id,
                text=msg,
                place_id=state.place_id,
                sim_min=sim_min,
                event_id=say_ev.id,
            )
            if pending_thinks:
                scheduler = session.info.get("think_scheduler")
                if scheduler is None:
                    try:
                        from app.sim.engine import sim_engine

                        scheduler = sim_engine.scheduler
                    except Exception:
                        scheduler = None
                if scheduler is not None:
                    for think in pending_thinks:
                        scheduler.enqueue(
                            npc_id=think["npc_id"],
                            trigger=think["trigger"],
                            observation=think["observation"],
                            priority=think.get("priority"),
                        )

        elif decision.action == "gesture":
            obs = f"Performed gesture: {decision.gesture}."
            broadcasts.append(
                ("npc_action", {"npc_id": npc.id, "action": "gesture", "plan": {"gesture": decision.gesture}})
            )

        elif decision.action == "look_at":
            obs = f"Looked at {decision.target}."
            broadcasts.append(
                ("npc_action", {"npc_id": npc.id, "action": "look_at", "plan": {"target": decision.target}})
            )

        elif decision.action == "talk_to":
            obs = f"Started talking to {decision.target}."
            broadcasts.append(
                ("npc_action", {"npc_id": npc.id, "action": "talk_to", "plan": {"target": decision.target, "message": decision.message}})
            )

        elif decision.action == "update_goal" and decision.goal:
            state.current_goal = decision.goal
            obs = f"Updated goal to: {decision.goal}"

        elif decision.action == "wait":
            state.activity = "idle"
            obs = f"Waited {decision.duration_min or 5} minutes."

        else:
            obs = f"Performed {decision.action}."

        if decision.action not in {"move_to", "wait"}:
            state.activity = "working"

        if decision.next_intent and decision.next_intent.strip():
            state.current_intent = decision.next_intent.strip()
        else:
            state.current_intent = None
        state.updated_sim_min = sim_min

        EventBus.record_event(
            session,
            sim_min=sim_min,
            event_type="action_finished" if ok else "action_failed",
            actors=[npc.id],
            place_id=state.place_id,
            description=obs,
            payload=decision.model_dump(),
            result="success" if ok else "failure",
            importance=0.45 if ok else 0.55,
            run_id=run_id,
        )
        return ExecutionOutcome(ok=ok, observation=obs, broadcasts=broadcasts)
