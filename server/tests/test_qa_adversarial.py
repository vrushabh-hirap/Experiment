from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import get_settings
from app.db.fts import ensure_fts
from app.db.models import Base, NPCState
from app.main import create_app
from app.voice.adapter import VoiceAdapter, VoiceBackendError
from scripts.seed_db import seed_session


def _setup_isolated_app(tmp_path, monkeypatch, name: str = "qa.db", admin_token: str = ""):
    db_path = tmp_path / name
    monkeypatch.setenv("MOHALLA_DB_PATH", str(db_path))
    monkeypatch.setenv("MOHALLA_SIM_LOOP", "false")
    monkeypatch.setenv("ADMIN_TOKEN", admin_token)
    get_settings.cache_clear()

    import app.db.session as session_mod
    session_mod._engine = None
    session_mod._SessionLocal = None

    engine = session_mod.get_engine()
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    with session_mod.get_db() as s:
        seed_session(s)
    return session_mod


def test_ws_rejects_client_npc_state_mutation_and_malformed_frames(tmp_path, monkeypatch):
    session_mod = _setup_isolated_app(tmp_path, monkeypatch, "qa_ws.db")
    with session_mod.get_db() as s:
        before = s.get(NPCState, "doctor_01")
        orig_pos = (before.tile_x, before.tile_y)

    with TestClient(create_app()) as client:
        with client.websocket_connect("/ws/world") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"

            # Attempt to hijack canonical NPC position over WS
            ws.send_json({"v": 1, "type": "npc_sync", "payload": {"npc_id": "doctor_01", "tile_x": 1, "tile_y": 1}})
            err1 = ws.receive_json()
            assert err1["type"] == "error"
            assert err1["payload"]["code"] == "server_owns_state"

            # Non-object JSON frame must not crash socket
            ws.send_text("[1, 2, 3]")
            err2 = ws.receive_json()
            assert err2["type"] == "error"
            assert err2["payload"]["code"] == "invalid_frame"

            # Malformed JSON must return error envelope
            ws.send_text("{bad json")
            err3 = ws.receive_json()
            assert err3["type"] == "error"
            assert err3["payload"]["code"] == "invalid_json"

            # Socket remains healthy afterward
            ws.send_json({"v": 1, "type": "ping", "payload": {}})
            assert ws.receive_json()["type"] == "pong"

    with session_mod.get_db() as s:
        after = s.get(NPCState, "doctor_01")
        assert (after.tile_x, after.tile_y) == orig_pos

    get_settings.cache_clear()


def test_admin_token_enforced_when_configured(tmp_path, monkeypatch):
    _setup_isolated_app(tmp_path, monkeypatch, "qa_admin.db", admin_token="secret-qa-token")
    with TestClient(create_app()) as client:
        # Missing token -> 401
        assert client.get("/api/admin/metrics").status_code == 401
        assert client.post("/api/admin/sim/control", json={"paused": True}).status_code == 401
        # Wrong token -> 401
        assert client.get("/api/admin/metrics", headers={"X-Admin-Token": "wrong"}).status_code == 401
        # Correct token -> 200
        assert client.get("/api/admin/metrics", headers={"X-Admin-Token": "secret-qa-token"}).status_code == 200
    get_settings.cache_clear()


def test_dashboard_escapes_html_to_prevent_xss(tmp_path, monkeypatch):
    _setup_isolated_app(tmp_path, monkeypatch, "qa_dash.db")
    with TestClient(create_app()) as client:
        resp = client.get("/dashboard")
        assert resp.status_code == 200
        assert "function esc(v)" in resp.text
        assert "${esc(ev.description || '')}" in resp.text
        assert "${esc((e.error || '').slice(0, 120))}" in resp.text
    get_settings.cache_clear()


async def test_voice_adapter_validates_audio_inputs():
    adapter = VoiceAdapter(base_url="http://127.0.0.1:9")

    # Empty / too short -> 400
    try:
        await adapter.transcribe_wav(b"")
        assert False, "expected VoiceBackendError for empty audio"
    except VoiceBackendError as exc:
        assert exc.status_code == 400

    # Non-WAV header -> 400
    try:
        await adapter.transcribe_wav(b"NOT_A_WAV_FILE" + b"\x00" * 64)
        assert False, "expected VoiceBackendError for invalid header"
    except VoiceBackendError as exc:
        assert exc.status_code == 400

    # Oversized (>10 MB) -> 413
    try:
        await adapter.transcribe_wav(b"RIFF\x00\x00\x00\x00WAVE" + b"\x00" * (10 * 1024 * 1024))
        assert False, "expected VoiceBackendError for oversized audio"
    except VoiceBackendError as exc:
        assert exc.status_code == 413
