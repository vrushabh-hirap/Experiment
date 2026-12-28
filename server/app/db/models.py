from __future__ import annotations

from sqlalchemy import (
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    text as sa_text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    metadata = MetaData()


class Place(Base):
    __tablename__ = "places"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    type: Mapped[str | None] = mapped_column(String, nullable=True)
    parent_id: Mapped[str | None] = mapped_column(String, ForeignKey("places.id"), nullable=True)
    rect_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    properties_json: Mapped[str | None] = mapped_column(Text, nullable=True)


class NPC(Base):
    __tablename__ = "npcs"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    profession: Mapped[str] = mapped_column(String, nullable=False)
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    background: Mapped[str | None] = mapped_column(Text, nullable=True)
    traits_json: Mapped[str] = mapped_column(Text, nullable=False)
    values_json: Mapped[str] = mapped_column(Text, nullable=False)
    fears_json: Mapped[str] = mapped_column(Text, nullable=False)
    speech_style: Mapped[str | None] = mapped_column(Text, nullable=True)
    long_term_goals_json: Mapped[str] = mapped_column(Text, nullable=False)
    home_place_id: Mapped[str | None] = mapped_column(String, ForeignKey("places.id"), nullable=True)
    work_place_id: Mapped[str | None] = mapped_column(String, ForeignKey("places.id"), nullable=True)
    baseline_mood: Mapped[str] = mapped_column(String, server_default="neutral")
    voice_id: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[str | None] = mapped_column(
        String, server_default=sa_text("CURRENT_TIMESTAMP")
    )


class NPCState(Base):
    __tablename__ = "npc_state"

    npc_id: Mapped[str] = mapped_column(
        String, ForeignKey("npcs.id", ondelete="CASCADE"), primary_key=True
    )
    place_id: Mapped[str | None] = mapped_column(String, ForeignKey("places.id"), nullable=True)
    tile_x: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tile_y: Mapped[int | None] = mapped_column(Integer, nullable=True)
    facing: Mapped[str] = mapped_column(String, server_default="south")
    activity: Mapped[str] = mapped_column(String, server_default="idle")
    current_action_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    current_intent: Mapped[str | None] = mapped_column(Text, nullable=True)
    current_goal: Mapped[str | None] = mapped_column(Text, nullable=True)
    mood: Mapped[str] = mapped_column(String, server_default="neutral")
    mood_intensity: Mapped[float] = mapped_column(Float, server_default="0.5")
    needs_json: Mapped[str] = mapped_column(Text, nullable=False)
    inventory_json: Mapped[str] = mapped_column(Text, nullable=False)
    is_sleeping: Mapped[int] = mapped_column(Integer, server_default="0")
    updated_sim_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    updated_at: Mapped[str | None] = mapped_column(
        String, server_default=sa_text("CURRENT_TIMESTAMP")
    )


class Memory(Base):
    __tablename__ = "memories"
    __table_args__ = (
        CheckConstraint(
            "type IN ('episodic','semantic','social','summary','hearsay')",
            name="ck_memories_type",
        ),
        CheckConstraint(
            "source_type IN ('direct','hearsay','summary','observation')",
            name="ck_memories_source_type",
        ),
        Index("idx_mem_npc_time", "npc_id", "sim_min"),
        Index("idx_mem_npc_people", "npc_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    npc_id: Mapped[str] = mapped_column(
        String, ForeignKey("npcs.id", ondelete="CASCADE"), nullable=False
    )
    type: Mapped[str] = mapped_column(String, nullable=False)
    sim_min: Mapped[int] = mapped_column(Integer, nullable=False)
    sim_time_text: Mapped[str] = mapped_column(String, nullable=False)
    people_json: Mapped[str] = mapped_column(Text, server_default="[]")
    location_id: Mapped[str | None] = mapped_column(String, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    importance: Mapped[float] = mapped_column(Float, nullable=False)
    emotion: Mapped[str | None] = mapped_column(String, nullable=True)
    source_type: Mapped[str] = mapped_column(String, server_default="direct")
    source_npc_id: Mapped[str | None] = mapped_column(String, nullable=True)
    source_memory_ids_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, server_default="1.0")
    last_accessed_sim_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    access_count: Mapped[int] = mapped_column(Integer, server_default="0")
    event_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[str | None] = mapped_column(
        String, server_default=sa_text("CURRENT_TIMESTAMP")
    )


class Relationship(Base):
    __tablename__ = "relationships"

    npc_id: Mapped[str] = mapped_column(String, primary_key=True)
    other_id: Mapped[str] = mapped_column(String, primary_key=True)
    trust: Mapped[float] = mapped_column(Float, server_default="0.5")
    affection: Mapped[float] = mapped_column(Float, server_default="0.5")
    respect: Mapped[float] = mapped_column(Float, server_default="0.5")
    familiarity: Mapped[float] = mapped_column(Float, server_default="0.0")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_sim_min: Mapped[int | None] = mapped_column(Integer, nullable=True)


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (Index("idx_events_time", "run_id", "sim_min"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str | None] = mapped_column(String, nullable=True)
    sim_min: Mapped[int] = mapped_column(Integer, nullable=False)
    sim_time_text: Mapped[str] = mapped_column(String, nullable=False)
    type: Mapped[str] = mapped_column(String, nullable=False)
    actors_json: Mapped[str] = mapped_column(Text, server_default="[]")
    place_id: Mapped[str | None] = mapped_column(String, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    payload_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    result: Mapped[str | None] = mapped_column(String, nullable=True)
    importance: Mapped[float | None] = mapped_column(Float, nullable=True)
    caused_by_event_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[str | None] = mapped_column(
        String, server_default=sa_text("CURRENT_TIMESTAMP")
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    participants_json: Mapped[str] = mapped_column(Text, nullable=False)
    place_id: Mapped[str | None] = mapped_column(String, nullable=True)
    started_sim_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ended_sim_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    topic: Mapped[str | None] = mapped_column(Text, nullable=True)
    transcript_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    outcome_json: Mapped[str | None] = mapped_column(Text, nullable=True)


class LLMCall(Base):
    __tablename__ = "llm_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str | None] = mapped_column(String, nullable=True)
    request_id: Mapped[str | None] = mapped_column(String, nullable=True)
    npc_id: Mapped[str | None] = mapped_column(String, nullable=True)
    purpose: Mapped[str | None] = mapped_column(String, nullable=True)
    tier: Mapped[int | None] = mapped_column(Integer, nullable=True)
    provider: Mapped[str | None] = mapped_column(String, nullable=True)
    model: Mapped[str | None] = mapped_column(String, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    success: Mapped[int | None] = mapped_column(Integer, nullable=True)
    parse_ok: Mapped[int | None] = mapped_column(Integer, nullable=True)
    schema_ok: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempt: Mapped[int] = mapped_column(Integer, server_default="1")
    sim_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[str | None] = mapped_column(
        String, server_default=sa_text("CURRENT_TIMESTAMP")
    )


class ProviderUsage(Base):
    __tablename__ = "provider_usage"

    provider: Mapped[str] = mapped_column(String, primary_key=True)
    model: Mapped[str] = mapped_column(String, primary_key=True)
    usage_date: Mapped[str] = mapped_column(String, primary_key=True)
    requests: Mapped[int] = mapped_column(Integer, server_default="0")
    tokens_in: Mapped[int] = mapped_column(Integer, server_default="0")
    tokens_out: Mapped[int] = mapped_column(Integer, server_default="0")
    window_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    cooldown_until: Mapped[str | None] = mapped_column(String, nullable=True)


class Run(Base):
    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str | None] = mapped_column(String, nullable=True)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    scenario_id: Mapped[str | None] = mapped_column(String, nullable=True)
    config_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String, server_default="running")
    sim_min_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sim_min_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    started_at: Mapped[str | None] = mapped_column(String, nullable=True)
    ended_at: Mapped[str | None] = mapped_column(String, nullable=True)
    metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)


class WorldObject(Base):
    __tablename__ = "world_objects"
    __table_args__ = (Index("idx_objects_place", "place_id"),)

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    type: Mapped[str | None] = mapped_column(String, nullable=True)
    place_id: Mapped[str | None] = mapped_column(String, ForeignKey("places.id"), nullable=True)
    tile_x: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tile_y: Mapped[int | None] = mapped_column(Integer, nullable=True)
    state_json: Mapped[str] = mapped_column(Text, nullable=False, server_default="{}")
    owner_npc_id: Mapped[str | None] = mapped_column(String, nullable=True)
    reserved_by: Mapped[str | None] = mapped_column(String, nullable=True)
    reserved_until_sim_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    affordances_json: Mapped[str] = mapped_column(Text, nullable=False, server_default="[]")


class Schedule(Base):
    __tablename__ = "schedules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    npc_id: Mapped[str] = mapped_column(
        String, ForeignKey("npcs.id", ondelete="CASCADE"), nullable=False
    )
    day_type: Mapped[str] = mapped_column(String, server_default="all")
    start_min: Mapped[int] = mapped_column(Integer, nullable=False)
    end_min: Mapped[int] = mapped_column(Integer, nullable=False)
    activity: Mapped[str] = mapped_column(String, nullable=False)
    place_id: Mapped[str | None] = mapped_column(String, ForeignKey("places.id"), nullable=True)
    priority: Mapped[int] = mapped_column(Integer, server_default="5")


class SimMeta(Base):
    __tablename__ = "sim_meta"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    value: Mapped[str | None] = mapped_column(Text, nullable=True)


class Knowledge(Base):
    """A canonical fact believed by an NPC, with provenance and confidence."""

    __tablename__ = "knowledge"
    __table_args__ = (
        UniqueConstraint("npc_id", "fact_key", name="uq_knowledge_npc_fact"),
        Index("idx_knowledge_npc_conf", "npc_id", "confidence"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    npc_id: Mapped[str] = mapped_column(
        String, ForeignKey("npcs.id", ondelete="CASCADE"), nullable=False
    )
    fact_key: Mapped[str] = mapped_column(String, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String, server_default="general")
    confidence: Mapped[float] = mapped_column(Float, server_default="0.9")
    hops: Mapped[int] = mapped_column(Integer, server_default="0")
    source_type: Mapped[str] = mapped_column(String, server_default="observation")
    source_npc_id: Mapped[str | None] = mapped_column(String, nullable=True)
    learned_sim_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    learned_time_text: Mapped[str | None] = mapped_column(String, nullable=True)
    last_updated_sim_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    active: Mapped[int] = mapped_column(Integer, server_default="1")
    event_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


class Promise(Base):
    """A commitment made by one NPC to another, checked against world state."""

    __tablename__ = "promises"
    __table_args__ = (
        Index("idx_promises_status_due", "status", "due_sim_min"),
        Index("idx_promises_from", "from_npc_id"),
        Index("idx_promises_to", "to_npc_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    from_npc_id: Mapped[str] = mapped_column(
        String, ForeignKey("npcs.id", ondelete="CASCADE"), nullable=False
    )
    to_npc_id: Mapped[str | None] = mapped_column(
        String, ForeignKey("npcs.id", ondelete="SET NULL"), nullable=True
    )
    task_key: Mapped[str] = mapped_column(String, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    object_id: Mapped[str | None] = mapped_column(String, nullable=True)
    due_sim_min: Mapped[int] = mapped_column(Integer, nullable=False)
    created_sim_min: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String, server_default="open")
    resolved_sim_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    evidence_event_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_conversation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
