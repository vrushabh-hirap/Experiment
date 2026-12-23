from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.db.models import Memory

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "her", "his", "i", "in", "is", "it", "me", "my",
    "of", "on", "or", "she", "that", "the", "their", "them", "they", "this",
    "to", "was", "we", "were", "what", "when", "where", "who", "with", "you",
    "your",
}


def _tokenize(text_str: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9_]+", text_str.lower()))
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


@dataclass
class ScoredMemory:
    memory: Memory
    score: float


class MemoryRetriever:
    def __init__(
        self,
        *,
        recency_weight: float = 0.25,
        importance_weight: float = 0.35,
        relevance_weight: float = 0.40,
        half_life_hours: float = 48.0,
        recent_boost_hours: float = 2.0,
        recent_boost_amount: float = 0.10,
    ) -> None:
        self.recency_weight = recency_weight
        self.importance_weight = importance_weight
        self.relevance_weight = relevance_weight
        self.half_life_hours = half_life_hours
        self.recent_boost_hours = recent_boost_hours
        self.recent_boost_amount = recent_boost_amount

    def search(
        self,
        session: Session,
        *,
        npc_id: str,
        query_text: str,
        current_sim_min: int,
        people: list[str] | None = None,
        k: int = 6,
        update_access: bool = True,
    ) -> list[ScoredMemory]:
        active_people = {p.lower() for p in (people or []) if p}
        query_tokens = _tokenize(query_text)
        candidates: dict[int, Memory] = {}

        # 1. FTS5 keyword candidates
        fts_terms = sorted(query_tokens | active_people)
        if fts_terms:
            fts_query = " OR ".join(f'"{term}"' for term in fts_terms[:12])
            try:
                rows = session.execute(
                    text(
                        """
                        SELECT m.id
                        FROM memories_fts f
                        JOIN memories m ON m.id = f.rowid
                        WHERE m.npc_id = :npc_id AND memories_fts MATCH :q
                        ORDER BY bm25(memories_fts)
                        LIMIT 30
                        """
                    ),
                    {"npc_id": npc_id, "q": fts_query},
                ).fetchall()
                ids = [r[0] for r in rows]
                if ids:
                    for m in session.scalars(select(Memory).where(Memory.id.in_(ids))):
                        candidates[m.id] = m
            except Exception:
                # Fallback gracefully if FTS query syntax has unexpected tokens
                pass

        # 2. Recent N memories
        recent_stmt = (
            select(Memory)
            .where(Memory.npc_id == npc_id)
            .order_by(Memory.sim_min.desc(), Memory.id.desc())
            .limit(30)
        )
        for m in session.scalars(recent_stmt):
            candidates[m.id] = m

        if not candidates:
            return []

        scored: list[ScoredMemory] = []
        for mem in candidates.values():
            last_access = mem.last_accessed_sim_min if mem.last_accessed_sim_min is not None else mem.sim_min
            hours_since = max(0.0, (current_sim_min - last_access) / 60.0)
            recency = math.exp(-math.log(2.0) * hours_since / self.half_life_hours)

            mem_tokens = _tokenize(mem.text)
            mem_people = {str(p).lower() for p in json.loads(mem.people_json or "[]")}

            overlap = len(query_tokens & mem_tokens)
            entity_overlap = len(active_people & mem_people)
            denom = max(1, len(query_tokens) + 2 * len(active_people))
            relevance = min(1.0, (overlap + 2.0 * entity_overlap) / denom)
            if active_people & mem_people:
                relevance = min(1.0, relevance + 0.30)

            score = (
                self.recency_weight * recency
                + self.importance_weight * float(mem.importance)
                + self.relevance_weight * relevance
            )
            if (current_sim_min - mem.sim_min) <= self.recent_boost_hours * 60.0:
                score += self.recent_boost_amount

            scored.append(ScoredMemory(memory=mem, score=round(score, 4)))

        scored.sort(key=lambda item: (item.score, item.memory.sim_min), reverse=True)

        # Deduplicate near-identical memory text
        selected: list[ScoredMemory] = []
        seen_texts: set[str] = set()
        for item in scored:
            norm = " ".join(item.memory.text.lower().split())
            if norm in seen_texts:
                continue
            seen_texts.add(norm)
            selected.append(item)
            if len(selected) >= k:
                break

        if update_access and selected:
            for item in selected:
                item.memory.last_accessed_sim_min = current_sim_min
                item.memory.access_count = int(item.memory.access_count or 0) + 1
            session.flush()

        return selected
