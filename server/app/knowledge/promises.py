from __future__ import annotations

import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Event, NPC, NPCState, Promise, WorldObject
from app.memory.importance import compute_importance
from app.memory.store import MemoryStore, format_sim_time
from app.rules.engine import RuleEngine
from app.world.events import EventBus


class PromiseService:
    """Create, check, fulfill, and penalize NPC promises against world state."""

    def __init__(
        self,
        *,
        memory_store: MemoryStore | None = None,
        rules: RuleEngine | None = None,
        persistent: bool = True,
    ) -> None:
        self.memory_store = memory_store or MemoryStore()
        self.rules = rules or RuleEngine()
        self.persistent = bool(persistent)

    # ----------------------------------------------------------------- writes
    def create(
        self,
        session: Session,
        *,
        from_npc_id: str,
        to_npc_id: str | None,
        task_key: str,
        description: str,
        object_id: str | None,
        due_sim_min: int,
        created_sim_min: int,
        source_conversation_id: int | None = None,
    ) -> Promise | None:
        if not self.persistent:
            return None
        # Avoid duplicate open promises for the exact same task between a pair.
        existing = session.scalar(
            select(Promise).where(
                Promise.from_npc_id == from_npc_id,
                Promise.to_npc_id == to_npc_id if to_npc_id is not None else Promise.to_npc_id.is_(None),
                Promise.task_key == task_key,
                Promise.status == "open",
            )
        )
        if existing is not None:
            return existing
        promise = Promise(
            from_npc_id=from_npc_id,
            to_npc_id=to_npc_id,
            task_key=task_key,
            description=description.strip(),
            object_id=object_id,
            due_sim_min=int(due_sim_min),
            created_sim_min=int(created_sim_min),
            status="open",
            source_conversation_id=source_conversation_id,
        )
        session.add(promise)
        session.flush()
        EventBus.record_event(
            session,
            sim_min=created_sim_min,
            event_type="promise_created",
            actors=[from_npc_id] + ([to_npc_id] if to_npc_id else []),
            description=(
                f"{self._name(session, from_npc_id)} promised "
                f"{self._name(session, to_npc_id) if to_npc_id else 'to help'}: {promise.description} "
                f"(due {format_sim_time(promise.due_sim_min)})"
            ),
            payload={
                "promise_id": promise.id,
                "task_key": task_key,
                "object_id": object_id,
                "due_sim_min": due_sim_min,
            },
            importance=0.65,
        )
        self.memory_store.write(
            session,
            npc_id=from_npc_id,
            text=(
                f"I promised {self._name(session, to_npc_id) if to_npc_id else 'to help'}: "
                f"{promise.description} (due {format_sim_time(promise.due_sim_min)})."
            ),
            sim_min=created_sim_min,
            importance=compute_importance("promise_made", goal_relevant=True),
            mem_type="social",
            people=[from_npc_id] + ([to_npc_id] if to_npc_id else []),
            location_id=self._place(session, from_npc_id),
            confidence=0.95,
        )
        return promise

    # ------------------------------------------------------------------ reads
    def open_for_npc(
        self,
        session: Session,
        npc_id: str,
        *,
        as_promiser: bool = True,
    ) -> list[Promise]:
        stmt = select(Promise).where(Promise.status == "open")
        if as_promiser:
            stmt = stmt.where(Promise.from_npc_id == npc_id)
        else:
            stmt = stmt.where(Promise.to_npc_id == npc_id)
        stmt = stmt.order_by(Promise.due_sim_min.asc(), Promise.id.asc())
        return list(session.scalars(stmt))

    def prompt_lines(self, session: Session, npc_id: str, *, limit: int = 5) -> list[str]:
        lines: list[str] = []
        for promise in self.open_for_npc(session, npc_id, as_promiser=True)[:limit]:
            target = self._name(session, promise.to_npc_id) if promise.to_npc_id else "someone"
            obj = f", object={promise.object_id}" if promise.object_id else ""
            lines.append(
                f"- [{promise.task_key}] {promise.description} "
                f"(promised to {target}, due {format_sim_time(promise.due_sim_min)}{obj})"
            )
        return lines

    def as_dicts(self, session: Session, npc_id: str) -> list[dict]:
        rows = list(
            session.scalars(
                select(Promise)
                .where((Promise.from_npc_id == npc_id) | (Promise.to_npc_id == npc_id))
                .order_by(Promise.created_sim_min.desc(), Promise.id.desc())
                .limit(20)
            )
        )
        return [promise_to_dict(p) for p in rows]

    # ------------------------------------------------------------- life cycle
    def on_object_repaired(
        self,
        session: Session,
        *,
        object_id: str,
        sim_min: int,
        actor_id: str | None = None,
        event_id: int | None = None,
    ) -> list[Promise]:
        task_key = f"repair:{object_id}"
        open_promises = list(
            session.scalars(
                select(Promise).where(
                    Promise.status == "open",
                    Promise.task_key == task_key,
                )
            )
        )
        resolved: list[Promise] = []
        for promise in open_promises:
            if actor_id and promise.from_npc_id != actor_id:
                continue
            self._fulfill(session, promise, sim_min=sim_min, evidence_event_id=event_id)
            resolved.append(promise)
        return resolved

    def check_lifecycle(
        self,
        session: Session,
        *,
        sim_min: int,
    ) -> dict[str, list[Promise]]:
        """Check open promises against world state/events and due times."""
        if not self.persistent:
            return {"fulfilled": [], "broken": []}
        fulfilled: list[Promise] = []
        broken: list[Promise] = []
        open_promises = list(
            session.scalars(
                select(Promise)
                .where(Promise.status == "open")
                .order_by(Promise.id.asc())
            )
        )
        for promise in open_promises:
            evidence_id = self._find_fulfillment_evidence(session, promise, sim_min)
            if evidence_id is not None:
                self._fulfill(session, promise, sim_min=sim_min, evidence_event_id=evidence_id)
                fulfilled.append(promise)
            elif sim_min > int(promise.due_sim_min):
                self._break(session, promise, sim_min=sim_min)
                broken.append(promise)
        return {"fulfilled": fulfilled, "broken": broken}

    def _find_fulfillment_evidence(
        self,
        session: Session,
        promise: Promise,
        sim_min: int,
    ) -> int | None:
        task = promise.task_key or ""
        obj_id = promise.object_id
        if task.startswith("repair:"):
            obj_id = obj_id or task.split(":", 1)[1]
            obj = session.get(WorldObject, obj_id) if obj_id else None
            if obj is None:
                return None
            state = json.loads(obj.state_json or "{}")
            if not bool(state.get("working", False)):
                return None
            repaired_at = state.get("repaired_at_sim_min")
            if repaired_at is not None and int(repaired_at) >= int(promise.created_sim_min):
                ev = session.scalar(
                    select(Event)
                    .where(
                        Event.type == "action_finished",
                        Event.sim_min >= int(promise.created_sim_min),
                        Event.actors_json.like(f'%"{promise.from_npc_id}"%'),
                    )
                    .order_by(Event.id.desc())
                    .limit(1)
                )
                return ev.id if ev is not None else None
            return None

        # Generic fallback: a successful action by the promiser mentioning the object.
        if obj_id:
            ev = session.scalar(
                select(Event)
                .where(
                    Event.type == "action_finished",
                    Event.sim_min >= int(promise.created_sim_min),
                    Event.sim_min <= sim_min,
                    Event.actors_json.like(f'%"{promise.from_npc_id}"%'),
                    Event.description.like(f"%{obj_id}%"),
                )
                .order_by(Event.id.desc())
                .limit(1)
            )
            if ev is not None:
                return ev.id
        return None

    def _fulfill(
        self,
        session: Session,
        promise: Promise,
        *,
        sim_min: int,
        evidence_event_id: int | None,
    ) -> None:
        promise.status = "fulfilled"
        promise.resolved_sim_min = sim_min
        promise.evidence_event_id = evidence_event_id
        session.flush()
        from_name = self._name(session, promise.from_npc_id)
        to_name = self._name(session, promise.to_npc_id) if promise.to_npc_id else "everyone"
        EventBus.record_event(
            session,
            sim_min=sim_min,
            event_type="promise_fulfilled",
            actors=[promise.from_npc_id] + ([promise.to_npc_id] if promise.to_npc_id else []),
            place_id=self._place(session, promise.from_npc_id),
            description=f"{from_name} kept their promise to {to_name}: {promise.description}",
            payload={"promise_id": promise.id, "task_key": promise.task_key},
            importance=0.7,
        )
        self.memory_store.write(
            session,
            npc_id=promise.from_npc_id,
            text=f"I kept my promise to {to_name}: {promise.description}.",
            sim_min=sim_min,
            importance=compute_importance("promise_fulfilled", goal_relevant=True),
            mem_type="social",
            people=[promise.from_npc_id] + ([promise.to_npc_id] if promise.to_npc_id else []),
            location_id=self._place(session, promise.from_npc_id),
            emotion="proud",
        )
        from_state = session.get(NPCState, promise.from_npc_id)
        if from_state is not None:
            self.rules.update_mood(session, state=from_state, new_mood="proud", intensity_delta=0.08, sim_min=sim_min)
        if promise.to_npc_id:
            self.rules.update_relationship(
                session,
                npc_id=promise.to_npc_id,
                other_id=promise.from_npc_id,
                sim_min=sim_min,
                trust_delta=0.08,
                respect_delta=0.06,
                affection_delta=0.03,
                note=f"Kept promise: {promise.description[:80]}",
            )
            self.memory_store.write(
                session,
                npc_id=promise.to_npc_id,
                text=f"{from_name} kept their promise: {promise.description}.",
                sim_min=sim_min,
                importance=compute_importance("promise_fulfilled", goal_relevant=True),
                mem_type="social",
                people=[promise.to_npc_id, promise.from_npc_id],
                location_id=self._place(session, promise.to_npc_id),
                emotion="grateful",
            )
            to_state = session.get(NPCState, promise.to_npc_id)
            if to_state is not None:
                self.rules.update_mood(session, state=to_state, new_mood="grateful", intensity_delta=0.08, sim_min=sim_min)

    def _break(self, session: Session, promise: Promise, *, sim_min: int) -> None:
        promise.status = "broken"
        promise.resolved_sim_min = sim_min
        session.flush()
        from_name = self._name(session, promise.from_npc_id)
        to_name = self._name(session, promise.to_npc_id) if promise.to_npc_id else "everyone"
        EventBus.record_event(
            session,
            sim_min=sim_min,
            event_type="promise_broken",
            actors=[promise.from_npc_id] + ([promise.to_npc_id] if promise.to_npc_id else []),
            place_id=self._place(session, promise.from_npc_id),
            description=f"{from_name} broke their promise to {to_name}: {promise.description}",
            payload={"promise_id": promise.id, "task_key": promise.task_key},
            result="failure",
            importance=0.75,
        )
        # Promiser feels guilty; promisee loses trust and respect.
        from_state = session.get(NPCState, promise.from_npc_id)
        if from_state is not None:
            self.rules.update_mood(session, state=from_state, new_mood="guilty", intensity_delta=0.2, sim_min=sim_min)
        self.memory_store.write(
            session,
            npc_id=promise.from_npc_id,
            text=f"I broke my promise to {to_name}: {promise.description}.",
            sim_min=sim_min,
            importance=compute_importance("promise_broken", goal_relevant=True),
            mem_type="social",
            people=[promise.from_npc_id] + ([promise.to_npc_id] if promise.to_npc_id else []),
            location_id=self._place(session, promise.from_npc_id),
            emotion="guilty",
        )
        if promise.to_npc_id:
            self.rules.update_relationship(
                session,
                npc_id=promise.to_npc_id,
                other_id=promise.from_npc_id,
                sim_min=sim_min,
                trust_delta=-0.20,
                respect_delta=-0.10,
                affection_delta=-0.04,
                note=f"Broke promise: {promise.description[:80]}",
            )
            self.memory_store.write(
                session,
                npc_id=promise.to_npc_id,
                text=f"{from_name} broke their promise to me: {promise.description}.",
                sim_min=sim_min,
                importance=compute_importance("promise_broken", goal_relevant=True),
                mem_type="social",
                people=[promise.to_npc_id, promise.from_npc_id],
                location_id=self._place(session, promise.to_npc_id),
                emotion="disappointed",
            )
            to_state = session.get(NPCState, promise.to_npc_id)
            if to_state is not None:
                self.rules.update_mood(session, state=to_state, new_mood="disappointed", intensity_delta=0.15, sim_min=sim_min)

    def _name(self, session: Session, npc_id: str | None) -> str:
        if not npc_id:
            return "everyone"
        npc = session.get(NPC, npc_id)
        return npc.name if npc is not None else npc_id

    def _place(self, session: Session, npc_id: str) -> str | None:
        state = session.get(NPCState, npc_id)
        return state.place_id if state is not None else None


def promise_to_dict(p: Promise) -> dict:
    return {
        "id": p.id,
        "from_npc_id": p.from_npc_id,
        "to_npc_id": p.to_npc_id,
        "task_key": p.task_key,
        "description": p.description,
        "object_id": p.object_id,
        "due_sim_min": p.due_sim_min,
        "created_sim_min": p.created_sim_min,
        "status": p.status,
        "resolved_sim_min": p.resolved_sim_min,
        "evidence_event_id": p.evidence_event_id,
        "source_conversation_id": p.source_conversation_id,
    }
