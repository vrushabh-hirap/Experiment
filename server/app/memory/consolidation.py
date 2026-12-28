from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Memory, NPC
from app.memory.importance import compute_importance
from app.memory.store import format_sim_time
from app.world.events import EventBus


@dataclass
class ConsolidationResult:
    npc_id: str
    clusters_summarized: int
    memories_referenced: int
    summary_ids: list[int]


def _already_consolidated_ids(session: Session, npc_id: str) -> set[int]:
    done: set[int] = set()
    rows = session.scalars(
        select(Memory.source_memory_ids_json).where(
            Memory.npc_id == npc_id,
            Memory.type == "summary",
            Memory.source_memory_ids_json.is_not(None),
        )
    )
    for raw in rows:
        try:
            ids = json.loads(raw or "[]")
            done.update(int(i) for i in ids)
        except (ValueError, TypeError):
            continue
    return done


def consolidate_npc_memories(
    session: Session,
    *,
    npc_id: str,
    sim_min: int,
    lookback_min: int = 1440 * 3,
    min_cluster_size: int = 2,
) -> ConsolidationResult:
    """Summarize related recent episodic memories into type='summary' rows.

    Original episodic memories are NEVER deleted or modified.
    Idempotent: skips any memory already referenced by an existing summary.
    """
    npc = session.get(NPC, npc_id)
    if npc is None:
        return ConsolidationResult(npc_id=npc_id, clusters_summarized=0, memories_referenced=0, summary_ids=[])

    already = _already_consolidated_ids(session, npc_id)
    cutoff = max(0, int(sim_min) - int(lookback_min))
    candidates = list(
        session.scalars(
            select(Memory)
            .where(
                Memory.npc_id == npc_id,
                Memory.type == "episodic",
                Memory.sim_min >= cutoff,
            )
            .order_by(Memory.sim_min.asc(), Memory.id.asc())
        )
    )
    fresh = [m for m in candidates if m.id not in already]
    if not fresh:
        return ConsolidationResult(npc_id=npc_id, clusters_summarized=0, memories_referenced=0, summary_ids=[])

    # Cluster by (location_id, sorted people involved)
    clusters: dict[tuple[str, tuple[str, ...]], list[Memory]] = defaultdict(list)
    for mem in fresh:
        loc = mem.location_id or "town"
        try:
            ppl = tuple(sorted(str(p) for p in json.loads(mem.people_json or "[]")))
        except (ValueError, TypeError):
            ppl = ()
        clusters[(loc, ppl)].append(mem)

    summary_ids: list[int] = []
    referenced = 0
    for (loc, ppl), items in clusters.items():
        if len(items) < min_cluster_size:
            continue
        source_ids = [m.id for m in items]
        others = [p for p in ppl if p != npc_id]
        who = ", ".join(others) if others else "myself"
        snippets = [m.text.strip().rstrip(".") for m in items[:3]]
        summary_text = (
            f"Summary ({format_sim_time(sim_min)}) at {loc} with {who}: "
            f"{len(items)} related events — " + "; ".join(snippets) + "."
        )
        summary = Memory(
            npc_id=npc_id,
            type="summary",
            sim_min=sim_min,
            sim_time_text=format_sim_time(sim_min),
            people_json=json.dumps(list(ppl)),
            location_id=loc,
            text=summary_text,
            importance=compute_importance("summary"),
            emotion=items[-1].emotion or "neutral",
            source_type="summary",
            source_memory_ids_json=json.dumps(source_ids),
            confidence=1.0,
            last_accessed_sim_min=sim_min,
            access_count=0,
        )
        session.add(summary)
        session.flush()
        summary_ids.append(summary.id)
        referenced += len(source_ids)

    if summary_ids:
        EventBus.record_event(
            session,
            sim_min=sim_min,
            event_type="memory_consolidated",
            actors=[npc_id],
            description=f"Consolidated {referenced} episodic memories into {len(summary_ids)} summary row(s).",
            payload={"summary_ids": summary_ids, "memories_referenced": referenced},
            importance=0.25,
        )

    return ConsolidationResult(
        npc_id=npc_id,
        clusters_summarized=len(summary_ids),
        memories_referenced=referenced,
        summary_ids=summary_ids,
    )


def consolidate_all_npcs(
    session: Session,
    *,
    sim_min: int,
    lookback_min: int = 1440 * 3,
    min_cluster_size: int = 2,
) -> list[ConsolidationResult]:
    npc_ids = list(session.scalars(select(NPC.id)))
    results: list[ConsolidationResult] = []
    for npc_id in npc_ids:
        res = consolidate_npc_memories(
            session,
            npc_id=npc_id,
            sim_min=sim_min,
            lookback_min=lookback_min,
            min_cluster_size=min_cluster_size,
        )
        if res.clusters_summarized > 0:
            results.append(res)
    return results
