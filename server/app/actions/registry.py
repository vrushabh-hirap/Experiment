from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ActionSpec:
    name: str
    params: str
    description: str


ACTION_CATALOG: dict[str, ActionSpec] = {
    "move_to": ActionSpec(
        "move_to",
        "target (place/npc/object id)",
        "Walk to a place, character, or object.",
    ),
    "talk_to": ActionSpec(
        "talk_to",
        "target (npc/player id), optional message",
        "Start or continue a conversation with someone.",
    ),
    "say": ActionSpec(
        "say",
        "message (<=200 chars)",
        "Speak aloud to nearby listeners.",
    ),
    "look_at": ActionSpec(
        "look_at",
        "target",
        "Turn to face a character or object.",
    ),
    "gesture": ActionSpec(
        "gesture",
        "gesture (wave|point|nod)",
        "Perform a physical gesture.",
    ),
    "use_object": ActionSpec(
        "use_object",
        "object, use (verb)",
        "Interact with an object (e.g. open, repair, order).",
    ),
    "pick_up": ActionSpec(
        "pick_up",
        "item or object",
        "Pick up an item from an object or place.",
    ),
    "give": ActionSpec(
        "give",
        "item, target",
        "Give an item from your inventory to someone nearby.",
    ),
    "inspect": ActionSpec(
        "inspect",
        "object or target",
        "Check an object's current state or stock.",
    ),
    "wait": ActionSpec(
        "wait",
        "duration_min (1..480)",
        "Pause or rest for a number of simulated minutes.",
    ),
    "update_goal": ActionSpec(
        "update_goal",
        "goal (short text)",
        "Set a new current objective.",
    ),
}


def get_allowed_actions(
    *,
    in_dialogue: bool = False,
    has_inventory: bool = False,
    has_objects_nearby: bool = True,
) -> list[ActionSpec]:
    allowed = ["move_to", "say", "look_at", "gesture", "wait", "update_goal"]
    if not in_dialogue:
        allowed.append("talk_to")
    if has_objects_nearby:
        allowed.extend(["inspect", "use_object", "pick_up"])
    if has_inventory:
        allowed.append("give")
    return [ACTION_CATALOG[name] for name in allowed if name in ACTION_CATALOG]
