from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Engine

FTS_STATEMENTS = [
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
        text,
        people_json,
        content='memories',
        content_rowid='id'
    );
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
        INSERT INTO memories_fts(rowid, text, people_json)
        VALUES (new.id, new.text, new.people_json);
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, text, people_json)
        VALUES ('delete', old.id, old.text, old.people_json);
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF text, people_json ON memories BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, text, people_json)
        VALUES ('delete', old.id, old.text, old.people_json);
        INSERT INTO memories_fts(rowid, text, people_json)
        VALUES (new.id, new.text, new.people_json);
    END;
    """,
]


def ensure_fts(engine: Engine) -> None:
    with engine.begin() as conn:
        for stmt in FTS_STATEMENTS:
            conn.execute(text(stmt))
