from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ConversationTurn(BaseModel):
    speaker: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=400)
    facts: list[str] = Field(default_factory=list)

    @field_validator("speaker", "text", mode="before")
    @classmethod
    def _strip(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("facts", mode="before")
    @classmethod
    def _clean_facts(cls, value):
        if not isinstance(value, list):
            return []
        return [str(v).strip() for v in value if str(v).strip()][:8]


class ConversationPromise(BaseModel):
    from_npc: str | None = Field(default=None, max_length=64)
    to_npc: str | None = Field(default=None, max_length=64)
    description: str = Field(..., min_length=1, max_length=240)
    task_key: str | None = Field(default=None, max_length=120)
    object_id: str | None = Field(default=None, max_length=80)
    due_in_min: int | None = Field(default=None, ge=10, le=2880)


class NPCConversationExchange(BaseModel):
    topic: str | None = Field(default=None, max_length=120)
    turns: list[ConversationTurn] = Field(min_length=1, max_length=8)
    promise: ConversationPromise | None = None
    warmth: float = Field(default=0.0, ge=-1.0, le=1.0)
    note: str | None = Field(default=None, max_length=200)
