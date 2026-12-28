from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings

_write_lock = asyncio.Lock()
_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None

_REQUIRED_TABLES = (
    "places",
    "npcs",
    "npc_state",
    "memories",
    "relationships",
    "events",
    "conversations",
    "llm_calls",
    "provider_usage",
    "runs",
    "world_objects",
    "sim_meta",
    "knowledge",
    "promises",
)


def _configure_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA busy_timeout=5000;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.close()


def get_engine() -> Engine:
    global _engine, _SessionLocal
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(
            settings.database_url,
            connect_args={"check_same_thread": False},
            future=True,
        )
        event.listen(_engine, "connect", _configure_sqlite_pragmas)
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, future=True)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal


@contextmanager
def get_db() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def get_write_lock() -> asyncio.Lock:
    return _write_lock


def check_db_health() -> dict[str, object]:
    try:
        engine = get_engine()
        with engine.connect() as conn:
            mode = conn.execute(text("PRAGMA journal_mode;")).scalar_one()
        existing = set(inspect(engine).get_table_names())
        missing = [table for table in _REQUIRED_TABLES if table not in existing]
        if missing:
            return {
                "ok": False,
                "journal_mode": str(mode),
                "schema_ready": False,
                "missing_tables": missing,
                "error": (
                    "Database schema is not initialized (missing: "
                    + ", ".join(missing)
                    + "). Run `python scripts/seed_db.py` from EXperiment/server."
                ),
            }
        return {"ok": True, "journal_mode": str(mode), "schema_ready": True}
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "schema_ready": False, "error": str(exc)}
