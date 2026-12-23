from __future__ import annotations

from app.actions.validator import WorldViewForValidation, validate_action
from app.schemas.actions import ActionDecision


def _world(inventory: dict[str, int] | None = None) -> WorldViewForValidation:
    return WorldViewForValidation(
        npc_id="doctor_01",
        place_id="clinic_lobby",
        inventory=inventory or {},
        known_places={
            "clinic_lobby": "Clinic Lobby",
            "clinic_room_1": "Clinic Room 1",
            "clinic_room_2": "Clinic Room 2",
        },
        known_npcs={"doctor_01": "Dr. Nora"},
        known_objects={
            "medicine_cabinet": {
                "name": "Medicine Cabinet",
                "place_id": "clinic_room_1",
                "affordances": ["open", "inspect"],
                "stock": {"fever_medicine": 1},
            }
        },
        nearby_entities={"player", "medicine_cabinet"},
    )


ALL_ACTIONS = {
    "move_to", "talk_to", "say", "look_at", "gesture",
    "use_object", "pick_up", "give", "inspect", "wait", "update_goal",
}


def test_alias_resolution_and_valid_actions():
    w = _world({"fever_medicine": 1})

    res_move = validate_action(
        ActionDecision(action="move_to", target="room 2", reason="Check patient"),
        ALL_ACTIONS,
        w,
    )
    assert res_move.ok and res_move.decision.target == "clinic_room_2"

    res_give = validate_action(
        ActionDecision(action="give", item="fever_medicine", target="the player", reason="Treat patient"),
        ALL_ACTIONS,
        w,
    )
    assert res_give.ok and res_give.decision.target == "player"

    res_use = validate_action(
        ActionDecision(action="use_object", object="cabinet", use="open", reason="Open cabinet"),
        ALL_ACTIONS,
        w,
    )
    assert res_use.ok and res_use.decision.object == "medicine_cabinet"


def test_invalid_action_preconditions():
    w = _world(inventory={})

    # Not allowed action
    r1 = validate_action(
        ActionDecision(action="wait", duration_min=5, reason="Wait"),
        {"say"},
        w,
    )
    assert not r1.ok

    # Missing inventory for give
    r2 = validate_action(
        ActionDecision(action="give", item="fever_medicine", target="player", reason="Give"),
        ALL_ACTIONS,
        w,
    )
    assert not r2.ok

    # Unknown target for move_to
    r3 = validate_action(
        ActionDecision(action="move_to", target="moon_base", reason="Go"),
        ALL_ACTIONS,
        w,
    )
    assert not r3.ok

    # Invalid use_object verb
    r4 = validate_action(
        ActionDecision(action="use_object", object="medicine_cabinet", use="fly", reason="Fly"),
        ALL_ACTIONS,
        w,
    )
    assert not r4.ok
