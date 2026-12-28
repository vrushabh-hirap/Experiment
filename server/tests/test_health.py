from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import get_settings
from app.db.fts import ensure_fts
from app.db.models import Base
from app.main import create_app
from scripts.seed_db import seed_session


def _use_temp_db(tmp_path, monkeypatch, name: str = "test_mohalla.db"):
    db_path = tmp_path / name
    monkeypatch.setenv("MOHALLA_DB_PATH", str(db_path))
    get_settings.cache_clear()

    # Reset cached engine so it picks up the temp DB path.
    import app.db.session as session_mod
    session_mod._engine = None
    session_mod._SessionLocal = None
    return session_mod


def test_health_reports_fresh_db_degraded_and_start_is_503(tmp_path, monkeypatch):
    session_mod = _use_temp_db(tmp_path, monkeypatch)

    with TestClient(create_app()) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["seeded"] is False
        assert body["npcs"] == 0
        assert body["db"]["ok"] is False
        assert body["db"]["schema_ready"] is False
        assert "npcs" in body["db"]["missing_tables"]

        start = client.post("/api/dialogue/start", json={"npc_id": "nora"})
        assert start.status_code == 503
        assert "seed_db.py" in start.json()["detail"]

    session_mod._engine = None
    session_mod._SessionLocal = None
    get_settings.cache_clear()


def test_health_reports_schema_without_seed_degraded(tmp_path, monkeypatch):
    session_mod = _use_temp_db(tmp_path, monkeypatch, "empty_schema.db")
    engine = session_mod.get_engine()
    Base.metadata.create_all(engine)
    ensure_fts(engine)

    with TestClient(create_app()) as client:
        body = client.get("/api/health").json()
        assert body["status"] == "degraded"
        assert body["db"]["ok"] is True
        assert body["db"]["schema_ready"] is True
        assert body["seeded"] is False
        assert body["npcs"] == 0

    session_mod._engine = None
    session_mod._SessionLocal = None
    get_settings.cache_clear()


def test_health_endpoint(tmp_path, monkeypatch):
    session_mod = _use_temp_db(tmp_path, monkeypatch)
    engine = session_mod.get_engine()
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    with session_mod.get_db() as session:
        seed_session(session)

    with TestClient(create_app()) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["seeded"] is True
        assert body["npcs"] == 10
        assert body["db"]["ok"] is True
        assert body["db"]["schema_ready"] is True
        assert body["db"]["journal_mode"] == "wal"

    session_mod._engine = None
    session_mod._SessionLocal = None
    get_settings.cache_clear()


def test_yaml_configs_load():
    settings = get_settings()
    assert "providers" in settings.llm_config
    assert "groq" in settings.llm_config["providers"]
    assert "ollama" in settings.llm_config["providers"]
    assert "clock" in settings.simulation_config
    assert "memory" in settings.simulation_config
