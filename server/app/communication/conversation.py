from __future__ import annotations

import json
import math
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.brain.context_builder import ContextBuilder
from app.communication.config import CommConfig
from app.db.models import Conversation, NPC, NPCState, Place, Relationship, SimMeta, WorldObject
from app.knowledge.facts import extract_fact_keys, get_fact_spec
from app.knowledge.promises import PromiseService
from app.knowledge.service import KnowledgeService
from app.memory.importance import compute_importance
from app.memory.retrieval import MemoryRetriever
from app.memory.store import MemoryStore, format_sim_time
from app.rules.engine import RuleEngine
from app.schemas.conversation import (
    ConversationPromise,
    ConversationTurn,
    NPCConversationExchange,
)
from app.world.events import EventBus

_SHAREABLE_CATEGORIES = {"problem", "player"}


def _topic_for_fact(fact_key: str) -> str:
    """Human-readable tier-0 conversation topic (also used in HUD toasts)."""
    spec = get_fact_spec(fact_key)
    if fact_key.startswith("machine:"):
        return "broken machine" if fact_key.endswith(":broken") else "machine repair"
    if fact_key == "problem:clinic_medicine_low":
        return "clinic medicine"
    return spec.category or "small talk"


def _meta_get(session: Session, key: str, default: str = "") -> str:
    row = session.get(SimMeta, key)
    return row.value if row is not None and row.value is not None else default


def _meta_set(session: Session, key: str, value: str) -> None:
    row = session.get(SimMeta, key)
    if row is None:
        session.add(SimMeta(key=key, value=value))
    else:
        row.value = value
    session.flush()


def _need_social(state: NPCState) -> float:
    try:
        needs = json.loads(state.needs_json or "{}")
    except (TypeError, ValueError):
        needs = {}
    return float(needs.get("social", 0.5))


def _bump_social(state: NPCState, floor: float = 0.85) -> None:
    try:
        needs = json.loads(state.needs_json or "{}")
    except (TypeError, ValueError):
        needs = {}
    needs["social"] = round(max(floor, float(needs.get("social", 0.0))), 4)
    state.needs_json = json.dumps(needs)


class ConversationEngine:
    """Meeting trigger + whole-exchange NPC conversation with validation."""

    def __init__(
        self,
        *,
        config: CommConfig | None = None,
        knowledge: KnowledgeService | None = None,
        promises: PromiseService | None = None,
        memory_store: MemoryStore | None = None,
        rules: RuleEngine | None = None,
        context_builder: ContextBuilder | None = None,
        retriever: MemoryRetriever | None = None,
    ) -> None:
        self.config = config or CommConfig()
        self.memory_store = memory_store or MemoryStore()
        self.rules = rules or RuleEngine()
        self.knowledge = knowledge or KnowledgeService(
            persistent=self.config.persistent_memory,
            hearsay_decay=self.config.hearsay_decay,
            min_confidence=self.config.hearsay_min_confidence,
            max_hops=self.config.max_hops,
            memory_store=self.memory_store,
        )
        self.promises = promises or PromiseService(
            memory_store=self.memory_store,
            rules=self.rules,
            persistent=self.config.persistent_memory,
        )
        self.context_builder = context_builder or ContextBuilder()
        self.retriever = retriever or MemoryRetriever()

    # ---------------------------------------------------------------- trigger
    async def maybe_meet(
        self,
        session: Session,
        *,
        sim_min: int,
        brain: Any,
        active_ids: list[str],
        broadcast: bool = False,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "conversations": 0,
            "broadcasts": [],
            "thinks": [],
            "events": [],
            "knowledge_shared": 0,
            "promises_created": 0,
        }
        if not self.config.enabled or brain is None or not active_ids:
            return result

        active = set(active_ids)
        states = {
            st.npc_id: st
            for st in session.scalars(select(NPCState))
            if st.npc_id in active
        }
        npcs = {n.id: n for n in session.scalars(select(NPC))}
        places = {p.id: p for p in session.scalars(select(Place))}

        # Eligible participants: awake, no urgent task/intent in progress.
        eligible: list[NPCState] = []
        for npc_id in sorted(states):
            st = states[npc_id]
            if npc_id not in npcs or not st.place_id:
                continue
            if bool(st.is_sleeping) or (st.activity or "").lower() == "sleep":
                continue
            if (st.current_intent or "").strip():
                continue
            eligible.append(st)
        if len(eligible) < 2:
            return result

        candidates: list[tuple[float, str, str, str, list[str], list[str]]] = []
        for i in range(len(eligible)):
            for j in range(i + 1, len(eligible)):
                a, b = eligible[i], eligible[j]
                if a.place_id != b.place_id:
                    continue
                if math.hypot((a.tile_x or 0) - (b.tile_x or 0), (a.tile_y or 0) - (b.tile_y or 0)) > self.config.meeting_radius_tiles:
                    continue
                if self._pair_on_cooldown(session, a.npc_id, b.npc_id, sim_min):
                    continue
                shareable_ab = self._shareable(self.knowledge, session, a.npc_id, b.npc_id)
                shareable_ba = self._shareable(self.knowledge, session, b.npc_id, a.npc_id)
                social_low = (
                    _need_social(a) < self.config.social_threshold
                    or _need_social(b) < self.config.social_threshold
                )
                has_problem = self._has_problem_knowledge(session, a.npc_id) or self._has_problem_knowledge(session, b.npc_id)
                open_promise = bool(self.promises.open_for_npc(session, a.npc_id) or self.promises.open_for_npc(session, b.npc_id))
                if not (social_low or shareable_ab or shareable_ba or has_problem or open_promise):
                    continue
                score = self._pair_priority(
                    session,
                    npcs,
                    a,
                    b,
                    shareable_ab,
                    shareable_ba,
                    social_low,
                )
                candidates.append(
                    (score, str(a.place_id or ""), a.npc_id, b.npc_id, shareable_ab, shareable_ba)
                )

        if not candidates:
            return result
        # Higher priority first; deterministic tie-break by place and npc ids.
        candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))

        used: set[str] = set()
        started = 0
        for _score, place_id, a_id, b_id, shareable_ab, shareable_ba in candidates:
            if started >= max(1, self.config.max_active_pair_per_tick):
                break
            if a_id in used or b_id in used:
                continue
            if self._npc_on_cooldown(session, a_id, sim_min) or self._npc_on_cooldown(session, b_id, sim_min):
                continue
            exchange_out = await self._run_exchange(
                session,
                a_id=a_id,
                b_id=b_id,
                sim_min=sim_min,
                brain=brain,
                broadcast=broadcast,
                shareable_ab=shareable_ab,
                shareable_ba=shareable_ba,
                npcs=npcs,
                places=places,
            )
            if exchange_out is None:
                continue
            used.update([a_id, b_id])
            started += 1
            result["conversations"] += 1
            result["broadcasts"].extend(exchange_out["broadcasts"])
            result["thinks"].extend(exchange_out["thinks"])
            result["events"].extend(exchange_out["events"])
            result["knowledge_shared"] += len(exchange_out["shared"])
            if exchange_out["promise"] is not None:
                result["promises_created"] += 1
        return result

    def _pair_cooldown_key(self, a: str, b: str) -> str:
        x, y = sorted([a, b])
        return f"conv_cooldown:{x}:{y}"

    def _pair_on_cooldown(self, session: Session, a: str, b: str, sim_min: int) -> bool:
        raw = _meta_get(session, self._pair_cooldown_key(a, b), "")
        if not raw:
            return False
        try:
            return int(float(raw)) > sim_min
        except ValueError:
            return False

    def _npc_on_cooldown(self, session: Session, npc_id: str, sim_min: int) -> bool:
        raw = _meta_get(session, f"conv_npc_cooldown:{npc_id}", "")
        if not raw:
            return False
        try:
            return int(float(raw)) > sim_min
        except ValueError:
            return False

    def _set_cooldowns(self, session: Session, a_id: str, b_id: str, sim_min: int) -> None:
        _meta_set(
            session,
            self._pair_cooldown_key(a_id, b_id),
            str(sim_min + int(self.config.pair_cooldown_min)),
        )
        npc_cd = int(getattr(self.config, "npc_cooldown_min", 20))
        _meta_set(session, f"conv_npc_cooldown:{a_id}", str(sim_min + npc_cd))
        _meta_set(session, f"conv_npc_cooldown:{b_id}", str(sim_min + npc_cd))

    def _shareable(
        self,
        knowledge: KnowledgeService,
        session: Session,
        from_id: str,
        to_id: str,
    ) -> list[str]:
        if not self.config.persistent_memory:
            return []
        out: list[str] = []
        for row in knowledge.list_beliefs(session, from_id):
            if row.category not in _SHAREABLE_CATEGORIES:
                continue
            if float(row.confidence) < self.config.hearsay_min_confidence:
                continue
            if row.fact_key.endswith(":broken") and knowledge.knows(
                session, to_id, f"{row.fact_key[: -len(':broken')]}:repaired"
            ):
                continue
            if knowledge.knows(session, to_id, row.fact_key) is None:
                out.append(row.fact_key)
        return out

    def _has_problem_knowledge(self, session: Session, npc_id: str) -> bool:
        if not self.config.persistent_memory:
            return False
        for row in self.knowledge.list_beliefs(session, npc_id):
            if row.category == "problem" and float(row.confidence) >= self.config.hearsay_min_confidence:
                return True
        return False

    def _pair_priority(
        self,
        session: Session,
        npcs: dict[str, NPC],
        a: NPCState,
        b: NPCState,
        shareable_ab: list[str],
        shareable_ba: list[str],
        social_low: bool,
    ) -> float:
        score = 1.0 if social_low else 0.0
        for from_id, to_id, facts in (
            (a.npc_id, b.npc_id, shareable_ab),
            (b.npc_id, a.npc_id, shareable_ba),
        ):
            receiver = npcs.get(to_id)
            receiver_is_engineer = receiver is not None and (receiver.profession or "").lower() == "engineer"
            for fact_key in facts:
                spec = get_fact_spec(fact_key)
                if spec.category == "problem":
                    score += 10.0 if (receiver_is_engineer or "engineer" in spec.description.lower()) else 6.0
                elif spec.category == "player":
                    score += 4.0
                else:
                    score += 1.0
        return score

    # --------------------------------------------------------------- exchange
    async def _run_exchange(
        self,
        session: Session,
        *,
        a_id: str,
        b_id: str,
        sim_min: int,
        brain: Any,
        broadcast: bool,
        shareable_ab: list[str],
        shareable_ba: list[str],
        npcs: dict[str, NPC],
        places: dict[str, Place],
    ) -> dict[str, Any] | None:
        a_state = session.get(NPCState, a_id)
        b_state = session.get(NPCState, b_id)
        a_npc = npcs.get(a_id) or session.get(NPC, a_id)
        b_npc = npcs.get(b_id) or session.get(NPC, b_id)
        if a_state is None or b_state is None or a_npc is None or b_npc is None:
            return None
        place_id = a_state.place_id
        place = places.get(place_id) if place_id else None
        place_name = place.name if place is not None else (place_id or "town")

        source = "tier0"
        rejected: list[str] = []
        exchange: NPCConversationExchange | None = None
        has_substantive = bool(shareable_ab or shareable_ba) or bool(
            self.promises.open_for_npc(session, a_id) or self.promises.open_for_npc(session, b_id)
        )
        if self.config.use_llm and (has_substantive or bool(getattr(self.config, "llm_for_small_talk", False))):
            prompt = self._build_prompt(
                session,
                a_id=a_id,
                b_id=b_id,
                a_npc=a_npc,
                b_npc=b_npc,
                a_state=a_state,
                b_state=b_state,
                place_id=place_id or "",
                place_name=place_name,
                sim_min=sim_min,
            )
            routed = await brain.router.generate_structured(
                purpose="npc_npc",
                messages=[
                    {"role": "system", "content": prompt.system_message},
                    {"role": "user", "content": prompt.user_message},
                ],
                schema_cls=NPCConversationExchange,
                npc_id=a_id,
                sim_min=sim_min,
                session=session,
            )
            if routed.parsed is not None:
                exchange, rejected = self._validate_exchange(
                    session,
                    routed.parsed,
                    a_id=a_id,
                    b_id=b_id,
                    a_name=a_npc.name,
                    b_name=b_npc.name,
                )
                if exchange is not None:
                    source = "llm"

        if exchange is None:
            exchange = self._tier0_exchange(
                session,
                a_id=a_id,
                b_id=b_id,
                a_npc=a_npc,
                b_npc=b_npc,
                a_state=a_state,
                b_state=b_state,
                place_name=place_name,
                sim_min=sim_min,
            )
            source = "tier0"

        if not exchange.turns:
            return None

        # Resolve promise participants (if any) before persisting the conversation.
        promise_spec = self._resolve_promise(
            exchange.promise,
            a_id=a_id,
            b_id=b_id,
            a_name=a_npc.name,
            b_name=b_npc.name,
            last_speaker=exchange.turns[-1].speaker,
            sim_min=sim_min,
        )

        transcript = [
            {
                "speaker": turn.speaker,
                "text": turn.text,
                "facts": list(turn.facts),
                "sim_min": sim_min,
            }
            for turn in exchange.turns[: self.config.max_exchange_turns]
        ]
        topic = (exchange.topic or self._default_topic(exchange)).strip()[:120]
        summary = self._summarize(turns=exchange.turns, a_npc=a_npc, b_npc=b_npc, topic=topic, place_name=place_name)

        convo = Conversation(
            kind="npc_npc",
            participants_json=json.dumps([a_id, b_id]),
            place_id=place_id,
            started_sim_min=sim_min,
            ended_sim_min=sim_min,
            topic=topic,
            transcript_json=json.dumps(transcript),
            summary=summary,
        )
        session.add(convo)
        session.flush()

        # Share facts only from speakers to listeners, enforcing knowledge at source.
        shared: list[dict[str, str]] = []
        if self.config.persistent_memory:
            seen_pairs: set[tuple[str, str, str]] = set()
            for turn in exchange.turns:
                other = b_id if turn.speaker == a_id else a_id
                for fact_key in turn.facts:
                    key = (turn.speaker, other, fact_key)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    learned = self.knowledge.share(
                        session,
                        from_npc_id=turn.speaker,
                        to_npc_id=other,
                        fact_key=fact_key,
                        sim_min=sim_min,
                    )
                    if learned:
                        shared.append({"from": turn.speaker, "to": other, "fact_key": fact_key})

        # Infer an obvious repair promise when a substantive exchange missed one.
        if promise_spec is None and self.config.persistent_memory:
            promise_spec = self._infer_promise(
                session,
                a_id=a_id,
                b_id=b_id,
                a_npc=a_npc,
                b_npc=b_npc,
                shared=shared,
                sim_min=sim_min,
            )
            if promise_spec is not None and exchange.promise is None:
                exchange.promise = ConversationPromise(
                    from_npc=promise_spec["from_npc_id"],
                    to_npc=promise_spec["to_npc_id"],
                    description=promise_spec["description"],
                    task_key=promise_spec["task_key"],
                    object_id=promise_spec["object_id"],
                    due_in_min=self.config.default_promise_due_min,
                )

        promise_row = None
        pending_thinks: list[dict[str, Any]] = []
        if promise_spec is not None and self.config.persistent_memory:
            promise_row = self.promises.create(
                session,
                from_npc_id=promise_spec["from_npc_id"],
                to_npc_id=promise_spec["to_npc_id"],
                task_key=promise_spec["task_key"],
                description=promise_spec["description"],
                object_id=promise_spec["object_id"],
                due_sim_min=promise_spec["due_sim_min"],
                created_sim_min=sim_min,
                source_conversation_id=convo.id,
            )
            if promise_row is not None:
                to_name = (
                    b_npc.name if promise_spec["to_npc_id"] == b_id else a_npc.name
                )
                pending_thinks.append(
                    {
                        "npc_id": promise_row.from_npc_id,
                        "trigger": "npc_conversation",
                        "priority": 7,
                        "observation": (
                            f"You promised {to_name}: {promise_row.description} "
                            f"(task_key={promise_row.task_key}, object={promise_row.object_id or 'none'}, "
                            f"due {format_sim_time(promise_row.due_sim_min)}). "
                            "Keep your promise using the available actions."
                        ),
                    }
                )

        # Relationship deltas and social need satisfaction.
        warmth = float(exchange.warmth or 0.0)
        pos = max(0.0, warmth)
        neg = min(0.0, warmth)
        deltas = {
            "trust": round(0.02 + 0.03 * pos + 0.03 * neg, 4),
            "affection": round(0.03 + 0.03 * pos + 0.03 * neg, 4),
            "respect": round(0.01 + 0.01 * pos, 4),
            "familiarity": 0.08,
        }
        for me, other in ((a_id, b_id), (b_id, a_id)):
            self.rules.update_relationship(
                session,
                npc_id=me,
                other_id=other,
                sim_min=sim_min,
                trust_delta=deltas["trust"],
                affection_delta=deltas["affection"],
                respect_delta=deltas["respect"],
                familiarity_delta=deltas["familiarity"],
                note=exchange.note or f"Talked at {place_name} ({format_sim_time(sim_min)})",
            )
        _bump_social(a_state)
        _bump_social(b_state)

        if self.config.persistent_memory:
            for me, other, other_npc in (
                (a_id, b_id, b_npc),
                (b_id, a_id, a_npc),
            ):
                self.memory_store.write(
                    session,
                    npc_id=me,
                    text=f"Talked with {other_npc.name} at {place_name}. {summary}",
                    sim_min=sim_min,
                    importance=compute_importance(
                        "social_interaction",
                        goal_relevant=bool(shared) or promise_row is not None,
                        involves_player=any("player" in f["fact_key"] for f in shared),
                    ),
                    mem_type="social",
                    people=[a_id, b_id],
                    location_id=place_id,
                    emotion=a_state.mood if me == a_id else b_state.mood,
                    confidence=0.95,
                )

        outcome = {
            "source": source,
            "topic": topic,
            "shared_facts": shared,
            "rejected": rejected,
            "promise_id": promise_row.id if promise_row is not None else None,
            "warmth": warmth,
            "relationship_deltas": deltas,
            "summary": summary,
        }
        convo.summary = summary
        convo.outcome_json = json.dumps(outcome)
        session.flush()

        ev = EventBus.record_event(
            session,
            sim_min=sim_min,
            event_type="npc_conversation",
            actors=[a_id, b_id],
            place_id=place_id,
            description=summary,
            payload={
                "conversation_id": convo.id,
                "topic": topic,
                "source": source,
                "shared_facts": shared,
                "promise_id": promise_row.id if promise_row is not None else None,
            },
            importance=0.5 if (shared or promise_row is not None) else 0.25,
        )
        self._set_cooldowns(session, a_id, b_id, sim_min)

        broadcasts: list[tuple[str, dict[str, Any]]] = []
        if broadcast:
            broadcasts.append(
                (
                    "npc_conversation",
                    {
                        "conversation_id": convo.id,
                        "participants": [a_id, b_id],
                        "place_id": place_id,
                        "topic": topic,
                        "source": source,
                        "turns": [
                            {"speaker": t.speaker, "text": t.text, "facts": list(t.facts)}
                            for t in exchange.turns
                        ],
                        "promise": (
                            {
                                "id": promise_row.id,
                                "from_npc_id": promise_row.from_npc_id,
                                "to_npc_id": promise_row.to_npc_id,
                                "description": promise_row.description,
                                "task_key": promise_row.task_key,
                                "due_sim_min": promise_row.due_sim_min,
                            }
                            if promise_row is not None
                            else None
                        ),
                        "shared_facts": shared,
                    },
                )
            )

        return {
            "conversation_id": convo.id,
            "shared": shared,
            "promise": promise_row,
            "broadcasts": broadcasts,
            "thinks": pending_thinks,
            "events": [f"npc_conversation:{a_id}+{b_id}:{topic}"],
            "event_id": ev.id,
        }

    def _build_prompt(
        self,
        session: Session,
        *,
        a_id: str,
        b_id: str,
        a_npc: NPC,
        b_npc: NPC,
        a_state: NPCState,
        b_state: NPCState,
        place_id: str,
        place_name: str,
        sim_min: int,
    ) -> Any:
        beliefs_a = self.knowledge.belief_lines(
            session, a_id, limit=self.config.beliefs_prompt_limit
        ) if self.config.persistent_memory else []
        beliefs_b = self.knowledge.belief_lines(
            session, b_id, limit=self.config.beliefs_prompt_limit
        ) if self.config.persistent_memory else []
        rel = session.get(Relationship, (a_id, b_id))
        rel_note = (
            f"trust={rel.trust:.2f}, affection={rel.affection:.2f}, familiarity={rel.familiarity:.2f}"
            if rel is not None
            else "no established relationship yet"
        )
        mem_hits = self.retriever.search(
            session,
            npc_id=a_id,
            query_text=f"{b_npc.name} conversation {place_name}",
            current_sim_min=sim_min,
            people=[a_id, b_id],
            k=4,
            update_access=False,
        )
        mem_lines = [
            f"- {m.memory.sim_time_text}: {m.memory.text}" for m in mem_hits
        ] or ["- None yet."]
        return self.context_builder.build_npc_npc_prompt(
            a_id=a_id,
            b_id=b_id,
            a_name=a_npc.name,
            b_name=b_npc.name,
            a_profession=a_npc.profession,
            b_profession=b_npc.profession,
            a_mood=a_state.mood,
            b_mood=b_state.mood,
            sim_time_text=format_sim_time(sim_min),
            place_name=place_name,
            place_id=place_id,
            relationship_note=rel_note,
            beliefs_a=beliefs_a,
            beliefs_b=beliefs_b,
            memories_lines=mem_lines,
        )

    # ------------------------------------------------------------- validation
    def _resolve_speaker(
        self,
        token: str | None,
        *,
        a_id: str,
        b_id: str,
        a_name: str,
        b_name: str,
    ) -> str | None:
        if not token:
            return None
        raw = token.strip()
        if not raw:
            return None
        lower = raw.lower()
        if lower in {a_id.lower(), a_name.lower(), a_name.split()[0].lower(), "a", "npc_a"}:
            return a_id
        if lower in {b_id.lower(), b_name.lower(), b_name.split()[0].lower(), "b", "npc_b"}:
            return b_id
        return None

    def _promise_rejection_reason(
        self,
        session: Session,
        *,
        from_id: str,
        task_key: str,
        object_id: str | None,
        description: str,
    ) -> str | None:
        """Reject promises the actor physically cannot keep (e.g. non-engineer repair)."""
        obj_id = (object_id or "").strip()
        task = (task_key or "").strip()
        if not obj_id and task.startswith("repair:"):
            obj_id = task.split(":", 1)[1].strip()
        is_repair = task.startswith("repair:") or (
            bool(obj_id)
            and any(w in description.lower() for w in ("repair", "fix", "mend"))
        )
        if not is_repair:
            return None
        if not obj_id:
            return "promise_missing_object"
        obj = session.get(WorldObject, obj_id)
        if obj is None:
            return f"promise_unknown_object:{obj_id}"
        state = json.loads(obj.state_json or "{}")
        if bool(state.get("working", False)):
            return f"promise_object_not_broken:{obj_id}"
        aff_meta: dict[str, Any] = {}
        try:
            for aff in json.loads(obj.affordances_json or "[]"):
                if isinstance(aff, dict) and str(aff.get("verb", "")).lower() == "repair":
                    aff_meta = aff
                    break
        except (TypeError, ValueError, json.JSONDecodeError):
            aff_meta = {}
        actor = session.get(NPC, from_id)
        required_skill = str(aff_meta.get("skill") or "engineer").strip().lower()
        if required_skill and (actor is None or (actor.profession or "").strip().lower() != required_skill):
            return f"promise_missing_skill:{from_id}:{required_skill}"
        requires_item = str(aff_meta.get("requires_item") or "").strip()
        if requires_item:
            actor_state = session.get(NPCState, from_id)
            inv = json.loads((actor_state.inventory_json if actor_state else None) or "{}")
            if int(inv.get(requires_item, 0)) <= 0:
                return f"promise_missing_item:{from_id}:{requires_item}"
        return None

    def _validate_exchange(
        self,
        session: Session,
        exchange: NPCConversationExchange,
        *,
        a_id: str,
        b_id: str,
        a_name: str,
        b_name: str,
    ) -> tuple[NPCConversationExchange | None, list[str]]:
        rejected: list[str] = []
        working: dict[str, set[str]] = {a_id: set(), b_id: set()}
        if self.config.persistent_memory:
            working[a_id] = {
                row.fact_key
                for row in self.knowledge.list_beliefs(session, a_id)
                if float(row.confidence) >= self.config.hearsay_min_confidence
            }
            working[b_id] = {
                row.fact_key
                for row in self.knowledge.list_beliefs(session, b_id)
                if float(row.confidence) >= self.config.hearsay_min_confidence
            }

        valid_turns: list[ConversationTurn] = []
        for raw_turn in exchange.turns[: self.config.max_exchange_turns]:
            speaker = self._resolve_speaker(
                raw_turn.speaker, a_id=a_id, b_id=b_id, a_name=a_name, b_name=b_name
            )
            if speaker is None:
                rejected.append(f"unknown_speaker:{raw_turn.speaker}")
                continue
            other = b_id if speaker == a_id else a_id
            text = raw_turn.text.strip()[:400]
            if not text:
                continue

            declared: list[str] = []
            unknown_declared = False
            for fact_key in raw_turn.facts:
                if fact_key in working[speaker]:
                    declared.append(fact_key)
                else:
                    unknown_declared = True
                    rejected.append(f"unknown_fact:{speaker}:{fact_key}")

            mentioned = extract_fact_keys(text, from_player=False)
            unverified = [fk for fk in mentioned if fk not in working[speaker]]
            for fk in unverified:
                rejected.append(f"unverified_claim:{speaker}:{fk}")
            if unknown_declared or unverified:
                # A turn that claims a fact the speaker cannot verify is not
                # trustworthy, even if the rest of the line is innocuous.
                continue

            all_facts: list[str] = []
            for fk in declared + [fk for fk in mentioned if fk in working[speaker]]:
                if fk not in all_facts:
                    all_facts.append(fk)
            # The listener now knows what was shared by this turn for the rest of
            # the transcript (so the next speaker may react to it).
            for fk in all_facts:
                working[other].add(fk)
            valid_turns.append(ConversationTurn(speaker=speaker, text=text, facts=all_facts))

        if not valid_turns:
            return None, rejected

        # Validate optional promise actor.
        promise = exchange.promise
        if promise is not None:
            from_id = self._resolve_speaker(
                promise.from_npc, a_id=a_id, b_id=b_id, a_name=a_name, b_name=b_name
            )
            if from_id is None:
                # Default to the last turn's speaker when unspecified.
                from_id = valid_turns[-1].speaker
            to_id = self._resolve_speaker(
                promise.to_npc, a_id=a_id, b_id=b_id, a_name=a_name, b_name=b_name
            )
            if to_id is None:
                to_id = b_id if from_id == a_id else a_id
            if from_id == to_id:
                rejected.append("promise_self")
                promise = None
            else:
                reason = self._promise_rejection_reason(
                    session,
                    from_id=from_id,
                    task_key=promise.task_key,
                    object_id=promise.object_id,
                    description=promise.description,
                )
                if reason is not None:
                    rejected.append(reason)
                    promise = None
                else:
                    promise = ConversationPromise(
                        from_npc=from_id,
                        to_npc=to_id,
                        description=promise.description,
                        task_key=promise.task_key,
                        object_id=promise.object_id,
                        due_in_min=promise.due_in_min,
                    )

        cleaned = NPCConversationExchange(
            topic=exchange.topic,
            turns=valid_turns,
            promise=promise,
            warmth=exchange.warmth,
            note=exchange.note,
        )
        return cleaned, rejected

    def _resolve_promise(
        self,
        promise: ConversationPromise | None,
        *,
        a_id: str,
        b_id: str,
        a_name: str,
        b_name: str,
        last_speaker: str,
        sim_min: int,
    ) -> dict[str, Any] | None:
        if promise is None:
            return None
        from_id = self._resolve_speaker(
            promise.from_npc, a_id=a_id, b_id=b_id, a_name=a_name, b_name=b_name
        ) or last_speaker
        to_id = self._resolve_speaker(
            promise.to_npc, a_id=a_id, b_id=b_id, a_name=a_name, b_name=b_name
        )
        if to_id is None:
            to_id = b_id if from_id == a_id else a_id
        if from_id not in (a_id, b_id) or to_id not in (a_id, b_id) or from_id == to_id:
            return None
        description = promise.description.strip() or "Keep my word."
        object_id = (promise.object_id or "").strip() or None
        task_key = (promise.task_key or "").strip()
        if not task_key:
            if object_id and any(w in description.lower() for w in ("repair", "fix", "mend")):
                task_key = f"repair:{object_id}"
            else:
                slug = re.sub(r"[^a-z0-9]+", "_", description.lower()).strip("_")[:60]
                task_key = f"promise:{slug or 'help'}"
        due_in = int(promise.due_in_min or self.config.default_promise_due_min)
        return {
            "from_npc_id": from_id,
            "to_npc_id": to_id,
            "description": description,
            "task_key": task_key,
            "object_id": object_id,
            "due_in_min": due_in,
            "due_sim_min": int(sim_min) + due_in,
        }

    def _infer_promise(
        self,
        session: Session,
        *,
        a_id: str,
        b_id: str,
        a_npc: NPC,
        b_npc: NPC,
        shared: list[dict[str, str]],
        sim_min: int,
    ) -> dict[str, Any] | None:
        for item in shared:
            fact_key = item["fact_key"]
            if not (fact_key.startswith("machine:") and fact_key.endswith(":broken")):
                continue
            obj_id = fact_key.split(":")[1]
            obj = session.get(WorldObject, obj_id)
            state = json.loads(obj.state_json or "{}") if obj is not None else {}
            if obj is not None and bool(state.get("working", False)):
                continue
            listener_id = item["to"]
            listener = b_npc if listener_id == b_id else a_npc
            if (listener.profession or "").lower() != "engineer":
                continue
            obj_name = obj.name if obj is not None else obj_id.replace("_", " ")
            task_key = f"repair:{obj_id}"
            description = f"I will repair the {obj_name}."
            if self._promise_rejection_reason(
                session,
                from_id=listener_id,
                task_key=task_key,
                object_id=obj_id,
                description=description,
            ) is not None:
                continue
            return {
                "from_npc_id": listener_id,
                "to_npc_id": item["from"],
                "description": description,
                "task_key": task_key,
                "object_id": obj_id,
                "due_sim_min": sim_min + int(self.config.default_promise_due_min),
            }
        return None

    # ----------------------------------------------------------- tier0 / misc
    def _tier0_exchange(
        self,
        session: Session,
        *,
        a_id: str,
        b_id: str,
        a_npc: NPC,
        b_npc: NPC,
        a_state: NPCState,
        b_state: NPCState,
        place_name: str,
        sim_min: int,
    ) -> NPCConversationExchange:
        share_ab = self._shareable(self.knowledge, session, a_id, b_id)
        share_ba = self._shareable(self.knowledge, session, b_id, a_id)

        def pick(facts: list[str]) -> str | None:
            if not facts:
                return None
            for key in facts:
                if key.startswith("machine:") and key.endswith(":broken"):
                    return key
            for key in facts:
                if get_fact_spec(key).category == "problem":
                    return key
            return facts[0]

        fact_ab = pick(share_ab)
        fact_ba = pick(share_ba)
        # Repair news is time-sensitive: lead with it so stale "broken" beliefs
        # are corrected instead of being reinforced by unrelated chatter.
        if fact_ab and fact_ba:
            ab_repaired = fact_ab.startswith("machine:") and fact_ab.endswith(":repaired")
            ba_repaired = fact_ba.startswith("machine:") and fact_ba.endswith(":repaired")
            if ba_repaired and not ab_repaired:
                fact_ab = None
            elif ab_repaired and not ba_repaired:
                fact_ba = None
        turns: list[ConversationTurn] = []
        promise: ConversationPromise | None = None
        topic = "small talk"
        warmth = 0.1

        if fact_ab:
            spec = get_fact_spec(fact_ab)
            topic = _topic_for_fact(fact_ab)
            turns.append(
                ConversationTurn(
                    speaker=a_id,
                    text=f"Hi {b_npc.name}, {spec.description}",
                    facts=[fact_ab],
                )
            )
            can_promise = False
            if (b_npc.profession or "").lower() == "engineer" and fact_ab.startswith("machine:") and fact_ab.endswith(":broken"):
                obj_id = fact_ab.split(":")[1]
                obj = session.get(WorldObject, obj_id)
                obj_name = obj.name if obj is not None else obj_id.replace("_", " ")
                description = f"I will repair the {obj_name}."
                can_promise = (
                    self._promise_rejection_reason(
                        session,
                        from_id=b_id,
                        task_key=f"repair:{obj_id}",
                        object_id=obj_id,
                        description=description,
                    )
                    is None
                )
                if can_promise:
                    turns.append(
                        ConversationTurn(
                            speaker=b_id,
                            text=f"Thanks for telling me, {a_npc.name}. I can fix the {obj_name}; I promise I'll repair it soon.",
                            facts=[],
                        )
                    )
                    promise = ConversationPromise(
                        from_npc=b_id,
                        to_npc=a_id,
                        description=description,
                        task_key=f"repair:{obj_id}",
                        object_id=obj_id,
                        due_in_min=self.config.default_promise_due_min,
                    )
                    warmth = 0.25
            if not can_promise:
                turns.append(
                    ConversationTurn(
                        speaker=b_id,
                        text=f"Thanks for telling me, {a_npc.name}. Good to know.",
                        facts=[],
                    )
                )
                warmth = 0.15
        elif fact_ba:
            spec = get_fact_spec(fact_ba)
            topic = _topic_for_fact(fact_ba)
            turns.append(
                ConversationTurn(
                    speaker=b_id,
                    text=f"Hi {a_npc.name}, {spec.description}",
                    facts=[fact_ba],
                )
            )
            can_promise = False
            if (a_npc.profession or "").lower() == "engineer" and fact_ba.startswith("machine:") and fact_ba.endswith(":broken"):
                obj_id = fact_ba.split(":")[1]
                obj = session.get(WorldObject, obj_id)
                obj_name = obj.name if obj is not None else obj_id.replace("_", " ")
                description = f"I will repair the {obj_name}."
                can_promise = (
                    self._promise_rejection_reason(
                        session,
                        from_id=a_id,
                        task_key=f"repair:{obj_id}",
                        object_id=obj_id,
                        description=description,
                    )
                    is None
                )
                if can_promise:
                    turns.append(
                        ConversationTurn(
                            speaker=a_id,
                            text=f"Thanks for telling me, {b_npc.name}. I can fix the {obj_name}; I promise I'll repair it soon.",
                            facts=[],
                        )
                    )
                    promise = ConversationPromise(
                        from_npc=a_id,
                        to_npc=b_id,
                        description=description,
                        task_key=f"repair:{obj_id}",
                        object_id=obj_id,
                        due_in_min=self.config.default_promise_due_min,
                    )
                    warmth = 0.25
            if not can_promise:
                turns.append(
                    ConversationTurn(
                        speaker=a_id,
                        text=f"Thanks for telling me, {b_npc.name}. Good to know.",
                        facts=[],
                    )
                )
                warmth = 0.15
        else:
            # Deterministic pleasantries keyed by place and time of day.
            minute_of_day = sim_min % 1440
            if minute_of_day < 720:
                greeting = f"Good morning, {b_npc.name}. Busy day at {place_name}?"
            elif minute_of_day < 1020:
                greeting = f"Hello {b_npc.name}, nice to see you at {place_name}."
            else:
                greeting = f"Good evening, {b_npc.name}. How has your day been?"
            turns.append(ConversationTurn(speaker=a_id, text=greeting, facts=[]))
            turns.append(
                ConversationTurn(
                    speaker=b_id,
                    text=f"It's going well, {a_npc.name}. Always good to catch up for a moment.",
                    facts=[],
                )
            )
        return NPCConversationExchange(
            topic=topic,
            turns=turns,
            promise=promise,
            warmth=warmth,
            note=None,
        )

    def _default_topic(self, exchange: NPCConversationExchange) -> str:
        for turn in exchange.turns:
            if turn.facts:
                spec = get_fact_spec(turn.facts[0])
                return spec.category if spec.category != "general" else "town news"
        return "small talk"

    def _summarize(
        self,
        *,
        turns: list[ConversationTurn],
        a_npc: NPC,
        b_npc: NPC,
        topic: str,
        place_name: str,
    ) -> str:
        names = {a_npc.id: a_npc.name, b_npc.id: b_npc.name}
        snippets = []
        for turn in turns[:2]:
            speaker_name = names.get(turn.speaker, turn.speaker)
            text = turn.text.strip()
            if len(text) > 90:
                text = text[:87].rstrip() + "..."
            snippets.append(f"{speaker_name}: \"{text}\"")
        if snippets:
            return (
                f"{a_npc.name} and {b_npc.name} talked at {place_name} about {topic}. "
                + " ".join(snippets)
            )
        return f"{a_npc.name} and {b_npc.name} talked at {place_name} about {topic}."
