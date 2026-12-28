from __future__ import annotations

from dataclasses import dataclass

PRIORITY_LOW = 1
PRIORITY_NORMAL = 5
PRIORITY_HIGH = 8
PRIORITY_PLAYER = 10


@dataclass(frozen=True)
class TriggerPolicy:
    uses_llm: bool
    priority: int


TRIGGER_TABLE: dict[str, TriggerPolicy] = {
    "schedule_change": TriggerPolicy(uses_llm=False, priority=PRIORITY_LOW),
    "need_threshold": TriggerPolicy(uses_llm=False, priority=PRIORITY_LOW),
    "routine_greeting": TriggerPolicy(uses_llm=False, priority=PRIORITY_LOW),
    "action_completed": TriggerPolicy(uses_llm=False, priority=PRIORITY_NORMAL),
    "meaningful_completion": TriggerPolicy(uses_llm=True, priority=PRIORITY_NORMAL),
    "daily_planning": TriggerPolicy(uses_llm=True, priority=PRIORITY_NORMAL),
    "action_failed": TriggerPolicy(uses_llm=True, priority=PRIORITY_NORMAL),
    "world_event": TriggerPolicy(uses_llm=True, priority=PRIORITY_HIGH),
    "npc_conversation": TriggerPolicy(uses_llm=True, priority=PRIORITY_NORMAL),
    "player_speech": TriggerPolicy(uses_llm=True, priority=PRIORITY_PLAYER),
}


def get_trigger_policy(trigger: str) -> TriggerPolicy:
    return TRIGGER_TABLE.get(trigger, TriggerPolicy(uses_llm=True, priority=PRIORITY_NORMAL))
