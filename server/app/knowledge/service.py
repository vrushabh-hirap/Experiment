from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Knowledge, Memory, NPC
from app.knowledge.facts import get_fact_spec
from app.memory.importance import compute_importance
from app.memory.store import MemoryStore, format_sim_time


class KnowledgeService:
    """Canonical fact beliefs with observation/hearsay provenance and decay.

    ``persistent=False`` models the "communication without persistent memory"
    ablation: perceptions and utterances still happen, but nothing is written to
    the knowledge/memory tables and no stored beliefs are injected into prompts.
    """

    def __init__(
        self,
        *,
        persistent: bool = True,
        hearsay_decay: float = 0.85,
        min_confidence: float = 0.2,
        max_hops: int = 5,
        memory_store: MemoryStore | None = None,
    ) -> None:
        self.persistent = bool(persistent)
        self.hearsay_decay = float(hearsay_decay)
        self.min_confidence = float(min_confidence)
        self.max_hops = int(max_hops)
        self.memory_store = memory_store or MemoryStore()

    # ------------------------------------------------------------------ reads
    def get_belief(
        self,
        session: Session,
        npc_id: str,
        fact_key: str,
    ) -> Knowledge | None:
        if not self.persistent:
            return None
        return session.scalar(
            select(Knowledge).where(
                Knowledge.npc_id == npc_id,
                Knowledge.fact_key == fact_key,
            )
        )

    def knows(
        self,
        session: Session,
        npc_id: str,
        fact_key: str,
        *,
        min_confidence: float | None = None,
    ) -> Knowledge | None:
        row = self.get_belief(session, npc_id, fact_key)
        if row is None or not bool(row.active):
            return None
        threshold = self.min_confidence if min_confidence is None else float(min_confidence)
        if float(row.confidence) < threshold:
            return None
        if self._is_superseded(session, row):
            return None
        return row

    def list_beliefs(
        self,
        session: Session,
        npc_id: str,
        *,
        active_only: bool = True,
        limit: int | None = None,
    ) -> list[Knowledge]:
        if not self.persistent:
            return []
        stmt = select(Knowledge).where(Knowledge.npc_id == npc_id)
        if active_only:
            stmt = stmt.where(Knowledge.active == 1)
        stmt = stmt.order_by(Knowledge.confidence.desc(), Knowledge.id.asc())
        rows = list(session.scalars(stmt))
        if active_only:
            # Hide stale machine state from prompts/sharing (e.g. "broken" after
            # the same NPC learned it was repaired), while keeping the row as
            # historical record in the database.
            rows = [row for row in rows if not self._is_superseded(session, row)]
        if limit is not None:
            rows = rows[: int(limit)]
        return rows

    def belief_lines(
        self,
        session: Session,
        npc_id: str,
        *,
        limit: int = 8,
        min_confidence: float | None = None,
    ) -> list[str]:
        threshold = self.min_confidence if min_confidence is None else float(min_confidence)
        lines: list[str] = []
        for row in self.list_beliefs(session, npc_id, limit=limit * 2):
            if float(row.confidence) < threshold:
                continue
            source = row.source_type
            if row.source_npc_id:
                source = f"{source} from {row.source_npc_id}"
            lines.append(
                f"- {row.fact_key}: {row.description} "
                f"(confidence {float(row.confidence):.2f}, hops {row.hops}, {source})"
            )
            if len(lines) >= limit:
                break
        return lines

    def as_dicts(self, session: Session, npc_id: str) -> list[dict]:
        return [
            {
                "fact_key": row.fact_key,
                "description": row.description,
                "category": row.category,
                "confidence": row.confidence,
                "hops": row.hops,
                "source_type": row.source_type,
                "source_npc_id": row.source_npc_id,
                "learned_sim_min": row.learned_sim_min,
                "learned_time_text": row.learned_time_text,
                "active": bool(row.active),
            }
            for row in self.list_beliefs(session, npc_id, active_only=False)
        ]

    # ----------------------------------------------------------------- writes
    @staticmethod
    def _counterpart_fact(fact_key: str) -> str | None:
        """Return the stale counterpart for state-changing machine facts."""
        if fact_key.startswith("machine:") and fact_key.endswith(":broken"):
            return fact_key[: -len(":broken")] + ":repaired"
        if fact_key.startswith("machine:") and fact_key.endswith(":repaired"):
            return fact_key[: -len(":repaired")] + ":broken"
        return None

    def _is_superseded(self, session: Session, row: Knowledge) -> bool:
        """True when a newer active belief contradicts this machine state."""
        counterpart_key = self._counterpart_fact(row.fact_key)
        if counterpart_key is None:
            return False
        counterpart = self.get_belief(session, row.npc_id, counterpart_key)
        if counterpart is None or not bool(counterpart.active):
            return False
        row_ts = int(row.last_updated_sim_min or 0)
        cp_ts = int(counterpart.last_updated_sim_min or 0)
        if cp_ts > row_ts:
            return True
        # Same-minute tie: the repair report is the newer state.
        return cp_ts == row_ts and row.fact_key.endswith(":broken")

    def observe(
        self,
        session: Session,
        *,
        npc_id: str,
        fact_key: str,
        sim_min: int,
        description: str | None = None,
        confidence: float | None = None,
        category: str | None = None,
        source_type: str = "observation",
        source_npc_id: str | None = None,
        event_id: int | None = None,
        hops: int = 0,
    ) -> Knowledge | None:
        if not self.persistent:
            return None
        spec = get_fact_spec(fact_key)
        desc = (description or spec.description).strip()
        conf = round(
            max(0.0, min(1.0, float(spec.confidence if confidence is None else confidence))),
            4,
        )
        cat = category or spec.category
        existing = self.get_belief(session, npc_id, fact_key)

        # A stale secondhand "broken" report must not overwrite first-hand (or
        # any) knowledge that the machine was already repaired. Direct
        # observation still wins, because the machine may have broken again.
        if fact_key.endswith(":broken") and source_type == "hearsay":
            repaired_key = self._counterpart_fact(fact_key)
            if repaired_key is not None and self.knows(session, npc_id, repaired_key):
                return None

        if existing is None:
            row = Knowledge(
                npc_id=npc_id,
                fact_key=fact_key,
                description=desc,
                category=cat,
                confidence=conf,
                hops=int(hops),
                source_type=source_type,
                source_npc_id=source_npc_id,
                learned_sim_min=sim_min,
                learned_time_text=format_sim_time(sim_min),
                last_updated_sim_min=sim_min,
                active=1,
                event_id=event_id,
            )
            session.add(row)
            session.flush()
            return row

        # Direct observation or a stronger/more proximate report overrides hearsay.
        if conf >= float(existing.confidence) or source_type in {"observation", "player"}:
            existing.description = desc
            existing.category = cat
            if conf >= float(existing.confidence):
                existing.confidence = conf
            if source_type in {"observation", "player"} or hops < int(existing.hops or 0):
                existing.hops = int(hops)
                existing.source_type = source_type
                existing.source_npc_id = source_npc_id
            existing.last_updated_sim_min = sim_min
            existing.active = 1
            if event_id is not None:
                existing.event_id = event_id
            session.flush()
        return existing

    def share(
        self,
        session: Session,
        *,
        from_npc_id: str,
        to_npc_id: str,
        fact_key: str,
        sim_min: int,
        event_id: int | None = None,
        write_memory: bool = True,
    ) -> bool:
        """Share a fact from one NPC to another with hop/confidence decay.

        Returns True only when the listener newly learns the fact (or upgrades it
        to a materially more confident report).
        """
        if not self.persistent:
            return False
        if not from_npc_id or not to_npc_id or from_npc_id == to_npc_id:
            return False
        source = self.knows(session, from_npc_id, fact_key)
        if source is None:
            return False
        if int(source.hops or 0) >= self.max_hops:
            return False
        new_hops = int(source.hops or 0) + 1
        new_conf = round(float(source.confidence) * self.hearsay_decay, 4)
        if new_conf < self.min_confidence:
            return False

        if fact_key.endswith(":broken"):
            repaired_key = self._counterpart_fact(fact_key)
            if repaired_key is not None and self.knows(session, to_npc_id, repaired_key):
                return False

        existing = self.get_belief(session, to_npc_id, fact_key)
        if existing is not None and bool(existing.active):
            if float(existing.confidence) >= new_conf or int(existing.hops or 0) <= new_hops:
                return False
            existing.confidence = new_conf
            existing.hops = new_hops
            existing.source_type = "hearsay"
            existing.source_npc_id = from_npc_id
            existing.description = source.description
            existing.last_updated_sim_min = sim_min
            existing.active = 1
            session.flush()
            newly_learned = False
        else:
            self.observe(
                session,
                npc_id=to_npc_id,
                fact_key=fact_key,
                sim_min=sim_min,
                description=source.description,
                confidence=new_conf,
                category=source.category,
                source_type="hearsay",
                source_npc_id=from_npc_id,
                event_id=event_id,
                hops=new_hops,
            )
            newly_learned = True

        if write_memory:
            speaker = session.get(NPC, from_npc_id)
            speaker_name = speaker.name if speaker is not None else from_npc_id
            self.memory_store.write(
                session,
                npc_id=to_npc_id,
                text=f"{speaker_name} told me: {source.description}",
                sim_min=sim_min,
                importance=compute_importance("hearsay", goal_relevant=source.category == "problem"),
                mem_type="hearsay",
                people=[to_npc_id, from_npc_id],
                source_type="hearsay",
                source_npc_id=from_npc_id,
                confidence=new_conf,
                event_id=event_id,
            )
            if newly_learned:
                # Keep a searchable trace on the speaker side too; this proves
                # information transfer in both knowledge and memory tables.
                self.memory_store.write(
                    session,
                    npc_id=from_npc_id,
                    text=f"I told {self._npc_name(session, to_npc_id)}: {source.description}",
                    sim_min=sim_min,
                    importance=compute_importance("hearsay", goal_relevant=source.category == "problem"),
                    mem_type="social",
                    people=[from_npc_id, to_npc_id],
                    location_id=None,
                    source_type="direct",
                    confidence=float(source.confidence),
                    event_id=event_id,
                )
        return newly_learned

    def share_known_facts_in_text(
        self,
        session: Session,
        *,
        speaker_id: str,
        text: str,
        listener_ids: list[str],
        sim_min: int,
        event_id: int | None = None,
        location_id: str | None = None,
        memory_prefix: str | None = None,
    ) -> list[dict]:
        """Match fact patterns in speech against what the speaker actually knows.

        Statements about facts the speaker does not know are ignored, so hearing
        `say` events can never inject unverified claims into another NPC's beliefs.
        """
        if not self.persistent or not speaker_id or not listener_ids:
            return []
        shared: list[dict] = []
        for fact_key in extract_known_facts(session, self, speaker_id, text):
            for listener_id in listener_ids:
                if listener_id == speaker_id:
                    continue
                learned = self.share(
                    session,
                    from_npc_id=speaker_id,
                    to_npc_id=listener_id,
                    fact_key=fact_key,
                    sim_min=sim_min,
                    event_id=event_id,
                )
                if learned:
                    shared.append(
                        {
                            "from": speaker_id,
                            "to": listener_id,
                            "fact_key": fact_key,
                        }
                    )
        return shared

    def _npc_name(self, session: Session, npc_id: str) -> str:
        npc = session.get(NPC, npc_id)
        return npc.name if npc is not None else npc_id

    def amplify_via_journalist(
        self,
        session: Session,
        *,
        journalist_id: str,
        fact_key: str,
        sim_min: int,
        target_npc_ids: list[str] | None = None,
        event_id: int | None = None,
    ) -> list[str]:
        """Broadcast a fact the journalist believes to other residents (notice board bulletin)."""
        if not self.persistent:
            return []
        journalist = session.get(NPC, journalist_id)
        if journalist is None or journalist.profession.lower() != "journalist":
            return []
        if self.knows(session, journalist_id, fact_key) is None:
            return []

        recipients = (
            list(target_npc_ids)
            if target_npc_ids is not None
            else [nid for nid in session.scalars(select(NPC.id)) if nid != journalist_id]
        )
        reached: list[str] = []
        for npc_id in recipients:
            if npc_id == journalist_id:
                continue
            if self.share(
                session,
                from_npc_id=journalist_id,
                to_npc_id=npc_id,
                fact_key=fact_key,
                sim_min=sim_min,
                event_id=event_id,
            ):
                reached.append(npc_id)
        return reached

    def get_rumor_stats(self, session: Session) -> dict:
        """Summarize active beliefs, hearsay counts, and average hop depth across town."""
        rows = list(session.scalars(select(Knowledge).where(Knowledge.active == 1)))
        if not rows:
            return {"total_beliefs": 0, "hearsay_count": 0, "avg_hops": 0.0, "max_hops": 0, "by_fact": {}}
        hearsay = [r for r in rows if r.source_type == "hearsay"]
        by_fact: dict[str, dict] = {}
        for r in rows:
            entry = by_fact.setdefault(r.fact_key, {"holders": 0, "max_hops": 0, "avg_confidence": 0.0, "_sum_conf": 0.0})
            entry["holders"] += 1
            entry["max_hops"] = max(entry["max_hops"], int(r.hops))
            entry["_sum_conf"] += float(r.confidence)
        for entry in by_fact.values():
            entry["avg_confidence"] = round(entry["_sum_conf"] / entry["holders"], 3)
            entry.pop("_sum_conf", None)
        return {
            "total_beliefs": len(rows),
            "hearsay_count": len(hearsay),
            "avg_hops": round(sum(int(r.hops) for r in rows) / len(rows), 2),
            "max_hops": max(int(r.hops) for r in rows),
            "by_fact": by_fact,
        }


def extract_known_facts(
    session: Session,
    service: KnowledgeService,
    speaker_id: str,
    text: str,
) -> list[str]:
    """Return facts mentioned in text that the speaker actually believes."""
    from app.knowledge.facts import extract_fact_keys

    mentioned = extract_fact_keys(text)
    if not mentioned:
        return []
    known: list[str] = []
    for fact_key in mentioned:
        if service.knows(session, speaker_id, fact_key) is not None:
            known.append(fact_key)
    return known
