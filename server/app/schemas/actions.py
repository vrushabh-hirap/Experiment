from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ActionName = Literal[
    "move_to",
    "talk_to",
    "say",
    "look_at",
    "gesture",
    "use_object",
    "pick_up",
    "give",
    "inspect",
    "wait",
    "update_goal",
]


class ActionDecision(BaseModel):
    action: ActionName
    target: str | None = None
    message: str | None = None
    item: str | None = None
    object: str | None = None
    use: str | None = None
    gesture: Literal["wave", "point", "nod"] | None = None
    duration_min: int | None = Field(default=None, ge=1, le=480)
    goal: str | None = None
    reason: str = Field(..., min_length=1, max_length=300)
    next_intent: str | None = Field(default=None, max_length=200)


class DialogueResponse(BaseModel):
    reply: str = Field(..., min_length=1, max_length=400)
    action: ActionDecision | None = None
    mood: str | None = Field(default=None, max_length=40)

    @field_validator("action", mode="before")
    @classmethod
    def _normalize_empty_action(cls, v: Any) -> Any:
        if v is None or v == "" or v == {}:
            return None
        if isinstance(v, dict):
            act = str(v.get("action", "")).strip().lower()
            if not act or act in {"none", "null"}:
                return None
        return v
