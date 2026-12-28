from __future__ import annotations

from dataclasses import dataclass

from app.schemas.actions import ActionDecision


@dataclass
class WorldViewForValidation:
    """Lightweight world snapshot used by the action validator (Phase 1+ compatible)."""

    npc_id: str
    place_id: str | None
    inventory: dict[str, int]
    known_places: dict[str, str]  # canonical_id -> display_name
    known_npcs: dict[str, str]    # canonical_id -> display_name
    known_objects: dict[str, dict]  # canonical_id -> {"name": str, "place_id": str, "affordances": list[str], "stock": dict}
    nearby_entities: set[str]


@dataclass
class ValidationResult:
    ok: bool
    decision: ActionDecision | None = None
    error: str | None = None


def resolve_alias(
    raw_target: str | None,
    world: WorldViewForValidation,
) -> str | None:
    if not raw_target:
        return None
    cleaned = raw_target.strip()
    lower = cleaned.lower()

    if lower in {"player", "the player", "you", "visitor"}:
        return "player"

    # Direct canonical match
    if cleaned in world.known_places or cleaned in world.known_npcs or cleaned in world.known_objects:
        return cleaned

    # Match by display name or common alias
    for mapping in (world.known_places, world.known_npcs):
        for cid, name in mapping.items():
            if name.lower() == lower or lower in name.lower():
                return cid

    for cid, obj in world.known_objects.items():
        name = str(obj.get("name", ""))
        if name.lower() == lower or lower in name.lower() or cid.lower() == lower:
            return cid

    if "doctor" in lower or "nora" in lower:
        for cid, name in world.known_npcs.items():
            if "nora" in name.lower() or "doctor" in cid.lower():
                return cid
    if "room 2" in lower or "patient" in lower:
        if "clinic_room_2" in world.known_places:
            return "clinic_room_2"
    if "room 1" in lower or "cabinet" in lower:
        if "medicine_cabinet" in world.known_objects:
            return "medicine_cabinet"
        if "clinic_room_1" in world.known_places:
            return "clinic_room_1"

    return None


def validate_action(
    decision: ActionDecision,
    allowed_actions: set[str],
    world: WorldViewForValidation,
) -> ValidationResult:
    if decision.action not in allowed_actions:
        return ValidationResult(
            ok=False,
            error=f"Action '{decision.action}' is not allowed in this context.",
        )

    updated = decision.model_copy()

    if decision.action == "say":
        msg = (decision.message or "").strip()
        if not msg:
            return ValidationResult(ok=False, error="'say' requires a non-empty message.")
        if len(msg) > 200:
            msg = msg[:197].rstrip() + "..."
        updated.message = msg
        return ValidationResult(ok=True, decision=updated)

    if decision.action == "gesture":
        if decision.gesture not in {"wave", "point", "nod"}:
            return ValidationResult(ok=False, error="'gesture' must be wave, point, or nod.")
        return ValidationResult(ok=True, decision=updated)

    if decision.action == "wait":
        dur = decision.duration_min if decision.duration_min is not None else 5
        if dur < 1 or dur > 480:
            return ValidationResult(ok=False, error="'wait' duration_min must be between 1 and 480.")
        updated.duration_min = dur
        return ValidationResult(ok=True, decision=updated)

    if decision.action == "update_goal":
        goal = (decision.goal or "").strip()
        if not goal or len(goal) > 160:
            return ValidationResult(ok=False, error="'update_goal' requires a goal (1..160 chars).")
        updated.goal = goal
        return ValidationResult(ok=True, decision=updated)

    if decision.action in {"move_to", "look_at", "talk_to"}:
        resolved = resolve_alias(decision.target, world)
        if not resolved:
            return ValidationResult(
                ok=False,
                error=f"Unknown target '{decision.target}' for {decision.action}.",
            )
        updated.target = resolved
        if decision.action == "talk_to" and decision.message and len(decision.message) > 200:
            updated.message = decision.message[:197].rstrip() + "..."
        return ValidationResult(ok=True, decision=updated)

    if decision.action in {"inspect", "use_object"}:
        raw_obj = decision.object or decision.target
        resolved = resolve_alias(raw_obj, world)
        if not resolved or resolved not in world.known_objects:
            # Allow inspect on the current place or a nearby entity (e.g. the player).
            if (
                decision.action == "inspect"
                and resolved
                and (resolved == world.place_id or resolved in world.nearby_entities)
            ):
                updated.target = resolved
                return ValidationResult(ok=True, decision=updated)
            return ValidationResult(
                ok=False,
                error=f"Unknown object '{raw_obj}' for {decision.action}.",
            )
        if resolved not in world.nearby_entities:
            return ValidationResult(
                ok=False,
                error=f"Object '{resolved}' is not nearby; move to it first.",
            )
        updated.object = resolved
        updated.target = resolved
        if decision.action == "use_object":
            verb = (decision.use or "").strip().lower()
            affordances = [str(a).lower() for a in world.known_objects[resolved].get("affordances", [])]
            if verb and affordances and verb not in affordances:
                # Accept unambiguous verb stems the model abbreviates, e.g.
                # "order" -> "order_stock".
                matches = [a for a in affordances if a.startswith(verb + "_")]
                if len(matches) == 1:
                    verb = matches[0]
            if not verb or (affordances and verb not in affordances):
                supported = ", ".join(affordances) if affordances else "use"
                return ValidationResult(
                    ok=False,
                    error=(
                        f"Object '{resolved}' does not support use='{decision.use}'. "
                        f"Supported uses: {supported}."
                    ),
                )
            updated.use = verb
        return ValidationResult(ok=True, decision=updated)

    if decision.action == "pick_up":
        item = (decision.item or "").strip()
        raw_obj = decision.object or decision.target
        resolved_obj = resolve_alias(raw_obj, world) if raw_obj else None
        if raw_obj and (not resolved_obj or resolved_obj not in world.known_objects):
            return ValidationResult(
                ok=False,
                error=f"Unknown object '{raw_obj}' for pick_up.",
            )
        if not resolved_obj:
            if not item:
                return ValidationResult(ok=False, error="'pick_up' requires an item or object.")
            nearby = sorted(
                cid
                for cid, obj in world.known_objects.items()
                if cid in world.nearby_entities
                and int(obj.get("stock", {}).get(item, 0)) > 0
            )
            if not nearby:
                return ValidationResult(
                    ok=False,
                    error=f"No nearby object has '{item}' in stock.",
                )
            resolved_obj = nearby[0]
        if resolved_obj not in world.nearby_entities:
            return ValidationResult(
                ok=False,
                error=f"Object '{resolved_obj}' is not nearby; move to it first.",
            )
        stock = world.known_objects[resolved_obj].get("stock", {})
        if not item:
            stocked = sorted(k for k, v in stock.items() if int(v) > 0)
            if len(stocked) == 1:
                item = stocked[0]
            else:
                return ValidationResult(
                    ok=False,
                    error=f"'pick_up' requires an item name for '{resolved_obj}'.",
                )
        if int(stock.get(item, 0)) <= 0:
            return ValidationResult(
                ok=False,
                error=f"Item '{item}' is out of stock in '{resolved_obj}'.",
            )
        updated.object = resolved_obj
        updated.target = resolved_obj
        updated.item = item
        return ValidationResult(ok=True, decision=updated)

    if decision.action == "give":
        item = (decision.item or "").strip()
        if not item:
            return ValidationResult(ok=False, error="'give' requires an item.")
        if world.inventory.get(item, 0) <= 0:
            return ValidationResult(
                ok=False,
                error=f"You do not have '{item}' in your inventory.",
            )
        resolved = resolve_alias(decision.target, world)
        if not resolved:
            return ValidationResult(ok=False, error=f"Unknown target '{decision.target}' for give.")
        if resolved not in world.nearby_entities and resolved != "player" and resolved != world.place_id:
            return ValidationResult(
                ok=False,
                error=(
                    f"Target '{resolved}' is not nearby to receive '{item}'. "
                    "Move closer to it first."
                ),
            )
        updated.target = resolved
        updated.item = item
        return ValidationResult(ok=True, decision=updated)

    return ValidationResult(ok=False, error=f"Unhandled action '{decision.action}'.")
