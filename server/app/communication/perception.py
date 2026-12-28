from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.communication.config import CommConfig
from app.db.models import NPC, NPCState
from app.knowledge.facts import extract_fact_keys
from app.knowledge.service import KnowledgeService
from app.memory.importance import compute_importance
from app.memory.store import MemoryStore


class PerceptionService:
    """Turns `say` actions into memories/knowledge for nearby listeners."""

    def __init__(
        self,
        knowledge: KnowledgeService,
        config: CommConfig | None = None,
        memory_store: MemoryStore | None = None,
    ) -> None:
        self.knowledge = knowledge
        self.config = config or CommConfig()
        self.memory_store = memory_store or MemoryStore()

    def on_say(
        self,
        session: Session,
        *,
        speaker_id: str,
        text: str,
        place_id: str | None,
        sim_min: int,
        event_id: int | None = None,
    ) -> list[dict]:
        """Record what nearby NPCs heard and return think jobs to enqueue."""
        if not place_id or not text.strip():
            return []
        speaker = session.get(NPC, speaker_id)
        speaker_name = speaker.name if speaker is not None else speaker_id
        listeners = [
            st
            for st in session.scalars(
                select(NPCState).where(
                    NPCState.place_id == place_id,
                    NPCState.npc_id != speaker_id,
                )
            )
        ]
        if not listeners:
            return []

        listener_ids = [st.npc_id for st in listeners]
        pending_thinks: list[dict] = []
        memory_enabled = bool(self.config.persistent_memory) and self.config.enabled
        clean_text = text.strip()

        if memory_enabled:
            # Only facts the speaker actually knows can propagate through speech.
            mentioned = [
                k
                for k in extract_fact_keys(clean_text)
                if self.knowledge.knows(session, speaker_id, k) is not None
            ]
            for st in listeners:
                self.memory_store.write(
                    session,
                    npc_id=st.npc_id,
                    text=f"I heard {speaker_name} say: \"{clean_text}\"",
                    sim_min=sim_min,
                    importance=compute_importance(
                        "dialogue_turn",
                        goal_relevant=bool(mentioned),
                    ),
                    mem_type="hearsay",
                    people=[st.npc_id, speaker_id],
                    location_id=place_id,
                    source_type="hearsay",
                    source_npc_id=speaker_id,
                    confidence=0.8,
                    event_id=event_id,
                )
            if mentioned:
                self.knowledge.share_known_facts_in_text(
                    session,
                    speaker_id=speaker_id,
                    text=clean_text,
                    listener_ids=listener_ids,
                    sim_min=sim_min,
                    event_id=event_id,
                    location_id=place_id,
                )

        for st in listeners:
            pending_thinks.append(
                {
                    "npc_id": st.npc_id,
                    "trigger": "world_event",
                    "observation": (
                        f"You heard {speaker_name} say at {place_id}: \"{clean_text}\""
                    ),
                    "priority": 5,
                }
            )
        return pending_thinks
