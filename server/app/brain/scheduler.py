from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field


@dataclass(order=True)
class ThinkJob:
    sort_key: tuple[int, int] = field(compare=True)
    npc_id: str = field(compare=False)
    trigger: str = field(compare=False)
    observation: str = field(compare=False)
    priority: int = field(compare=False)
    generation: int = field(compare=False)


class ThinkScheduler:
    """Priority queue with per-NPC generation counters and stale-job discarding."""

    def __init__(self) -> None:
        self._heap: list[ThinkJob] = []
        self._seq = itertools.count()
        self._generations: dict[str, int] = {}
        self._active_npcs: set[str] = set()

    def enqueue(
        self,
        *,
        npc_id: str,
        trigger: str,
        observation: str = "",
        priority: int = 5,
    ) -> ThinkJob:
        gen = self._generations.get(npc_id, 0) + 1
        self._generations[npc_id] = gen
        job = ThinkJob(
            sort_key=(-priority, next(self._seq)),
            npc_id=npc_id,
            trigger=trigger,
            observation=observation,
            priority=priority,
            generation=gen,
        )
        heapq.heappush(self._heap, job)
        return job

    def pop_next(self) -> ThinkJob | None:
        skipped: list[ThinkJob] = []
        chosen: ThinkJob | None = None
        while self._heap:
            job = heapq.heappop(self._heap)
            # Discard stale generations superseded by a newer request for this NPC
            if job.generation < self._generations.get(job.npc_id, 0):
                continue
            if job.npc_id in self._active_npcs:
                skipped.append(job)
                continue
            chosen = job
            self._active_npcs.add(job.npc_id)
            break
        for s in skipped:
            heapq.heappush(self._heap, s)
        return chosen

    def mark_done(self, npc_id: str) -> None:
        self._active_npcs.discard(npc_id)

    def cancel(self, npc_id: str) -> None:
        """Discard queued/stale work for an NPC after an authoritative interrupt."""
        gen = self._generations.get(npc_id, 0) + 1
        self._generations[npc_id] = gen

    def is_stale(self, job: ThinkJob) -> bool:
        return job.generation < self._generations.get(job.npc_id, 0)

    def pending_npc_ids(self) -> set[str]:
        return {
            j.npc_id
            for j in self._heap
            if j.generation == self._generations.get(j.npc_id, 0)
        }

    def queue_len(self) -> int:
        return sum(
            1 for j in self._heap if j.generation == self._generations.get(j.npc_id, 0)
        )
