"""Interactive or scripted CLI chat with Dr. Nora (Phase 1).

Usage:
    python scripts/chat_doctor.py
    python scripts/chat_doctor.py --say "The patient in room 2 needs medicine."
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.brain.loop import NPCBrain
from app.db.fts import ensure_fts
from app.db.models import Base
from app.db.session import get_db, get_engine
from app.llm.router import LLMRouter
from scripts.seed_db import seed_session


async def run_chat(single_say: str | None) -> None:
    engine = get_engine()
    Base.metadata.create_all(engine)
    ensure_fts(engine)

    with get_db() as session:
        seed_session(session)
        brain = NPCBrain(LLMRouter())
        turns: list[str] = []
        sim_min = 540

        if single_say:
            out = await brain.reply_to_player(
                session,
                npc_id="doctor_01",
                player_message=single_say,
                recent_turns=turns,
                sim_min=sim_min,
            )
            session.commit()
            print(f"Dr. Nora ({out.mood}, via {out.provider}): {out.reply}")
            if out.action_taken:
                print(f"  [Action] {out.action_taken.model_dump(exclude_none=True)}")
            return

        print("Chatting with Dr. Nora (type 'quit' to exit).")
        while True:
            user_text = input("You: ").strip()
            if not user_text or user_text.lower() in {"quit", "exit"}:
                break
            out = await brain.reply_to_player(
                session,
                npc_id="doctor_01",
                player_message=user_text,
                recent_turns=turns,
                sim_min=sim_min,
            )
            session.commit()
            turns.extend([f"player: {user_text}", f"doctor_01: {out.reply}"])
            sim_min += 2
            print(f"Dr. Nora ({out.mood}, via {out.provider}): {out.reply}")
            if out.action_taken:
                print(f"  [Action] {out.action_taken.model_dump(exclude_none=True)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--say", type=str, default=None, help="Send a single message and exit")
    args = parser.parse_args()
    asyncio.run(run_chat(args.say))


if __name__ == "__main__":
    main()
