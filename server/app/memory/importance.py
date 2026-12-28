from __future__ import annotations

BASE_IMPORTANCE: dict[str, float] = {
    "greeting": 0.15,
    "small_talk": 0.15,
    "task_completed": 0.55,
    "repair": 0.55,
    "promise_made": 0.70,
    "promise_fulfilled": 0.70,
    "resource_empty": 0.80,
    "conflict": 0.85,
    "promise_broken": 0.85,
    "player_fact": 0.65,
    "problem_observed": 0.70,
    "summary": 0.60,
    "dialogue_turn": 0.45,
    "hearsay": 0.55,
    "social_interaction": 0.35,
}


def compute_importance(
    event_kind: str,
    *,
    goal_relevant: bool = False,
    involves_player: bool = False,
    first_meeting: bool = False,
) -> float:
    score = BASE_IMPORTANCE.get(event_kind, 0.40)
    if goal_relevant:
        score += 0.15
    if involves_player:
        score += 0.10
    if first_meeting:
        score += 0.20
    return round(max(0.0, min(1.0, score)), 3)
