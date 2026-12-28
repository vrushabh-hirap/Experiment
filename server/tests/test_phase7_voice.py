from __future__ import annotations

import json

from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import get_settings
from app.db.fts import ensure_fts
from app.db.models import Base, Conversation, LLMCall, NPC
from app.llm.providers.fake import FakeLLMProvider
from app.llm.router import LLMRouter
from app.main import create_app
from app.voice.adapter import TTSAudio, VoiceBackendError
from scripts.seed_db import seed_session


def _setup_test_db(tmp_path, monkeypatch, name: str = "p7.db"):
    db_path = tmp_path / name
    monkeypatch.setenv("MOHALLA_DB_PATH", str(db_path))
    monkeypatch.setenv("MOHALLA_SIM_LOOP", "false")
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


def test_voice_profiles_and_unique_voice_ids(tmp_path, monkeypatch):
    _setup_test_db(tmp_path, monkeypatch, "p7_voices.db")
    with TestClient(create_app()) as client:
        resp = client.get("/api/voice/profiles")
        assert resp.status_code == 200
        profiles = resp.json()["profiles"]
        assert len(profiles) == 10
        voice_ids = [p["voice_id"] for p in profiles]
        assert len(set(voice_ids)) == 10  # every NPC has a distinct voice_id
        by_id = {p["npc_id"]: p["voice_id"] for p in profiles}
        assert by_id["doctor_01"] == "bf_emma"
        assert by_id["leo"] == "bm_george"
    get_settings.cache_clear()


def test_voice_stt_and_tts_proxy_contract(tmp_path, monkeypatch):
    _setup_test_db(tmp_path, monkeypatch, "p7_proxy.db")
    import app.api.voice as voice_api

    class _FakeVoiceAdapter:
        async def health(self):
            return {"reachable": True, "ok": True, "provider": "kokoro", "stt_provider": "faster-whisper"}

        async def transcribe_wav(self, wav_bytes: bytes):
            assert len(wav_bytes) >= 44
            return {"text": "Hello Dr. Nora", "provider": "faster-whisper"}

        async def synthesize(self, *, text: str, voice_id: str, npc_id: str = "", speaking_rate: float = 1.0):
            assert text == "Hello back!"
            assert voice_id == "bf_emma"
            assert npc_id == "doctor_01"
            return TTSAudio(wav_bytes=b"RIFF" + b"\x00" * 44, provider="kokoro", voice_id=voice_id, cache_status="HIT")

    monkeypatch.setattr(voice_api, "voice_adapter", _FakeVoiceAdapter())

    with TestClient(create_app()) as client:
        h = client.get("/api/voice/health")
        assert h.status_code == 200
        assert h.json()["ok"] is True
        assert h.json()["npc_profiles"] == 10

        stt = client.post("/api/voice/stt", content=b"RIFF" + b"\x00" * 80, headers={"Content-Type": "audio/wav"})
        assert stt.status_code == 200
        assert stt.json()["text"] == "Hello Dr. Nora"

        tts = client.post("/api/voice/tts", json={"text": "Hello back!", "npc_id": "nora"})
        assert tts.status_code == 200
        assert tts.headers["content-type"] == "audio/wav"
        assert tts.headers["x-voice-id"] == "bf_emma"
        assert tts.headers["x-cache"] == "HIT"

    get_settings.cache_clear()


def test_voice_proxy_reports_503_when_backend_fails(tmp_path, monkeypatch):
    _setup_test_db(tmp_path, monkeypatch, "p7_err.db")
    import app.api.voice as voice_api

    class _DownVoiceAdapter:
        async def health(self):
            return {"reachable": False, "ok": False, "error": "down"}

        async def transcribe_wav(self, wav_bytes: bytes):
            raise VoiceBackendError("STT model missing", status_code=503)

        async def synthesize(self, *, text: str, voice_id: str, npc_id: str = "", speaking_rate: float = 1.0):
            raise VoiceBackendError("TTS model missing", status_code=503)

    monkeypatch.setattr(voice_api, "voice_adapter", _DownVoiceAdapter())

    with TestClient(create_app()) as client:
        assert client.get("/api/voice/health").json()["reachable"] is False
        assert client.post("/api/voice/stt", content=b"RIFF" + b"\x00" * 80).status_code == 503
        assert client.post("/api/voice/tts", json={"text": "Hi", "npc_id": "doctor_01"}).status_code == 503

    get_settings.cache_clear()


def test_streaming_dialogue_delta_animation_and_rich_summary(tmp_path, monkeypatch):
    session_mod = _setup_test_db(tmp_path, monkeypatch, "p7_stream.db")
    import app.api.dialogue as dlg_mod

    fake = FakeLLMProvider(
        name="groq",
        model="fake-p7",
        tier=2,
        responses=[
            json.dumps({
                "reply": "Good morning! The clinic is calm today and medicine stock is ready.",
                "mood": "happy",
                "action": None,
            })
        ],
    )
    monkeypatch.setattr(
        dlg_mod,
        "get_router",
        lambda: LLMRouter(providers={"groq": fake}, routing={"dialogue": ["groq"]}),
    )

    with TestClient(create_app()) as client:
        with client.websocket_connect("/ws/world") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"

            start = client.post("/api/dialogue/start", json={"npc_id": "nora"})
            assert start.status_code == 200
            start_body = start.json()
            assert start_body["voice_id"] == "bf_emma"
            assert "animation" in start_body
            sid = start_body["session_id"]

            msg = client.post(
                "/api/dialogue/message",
                json={"session_id": sid, "text": "How is the clinic today?"},
            )
            assert msg.status_code == 200
            body = msg.json()
            assert body["voice_id"] == "bf_emma"
            assert body["animation"] == "talk_happy"
            assert body["speech"]["animation"] == "talk_happy"

            deltas = []
            while True:
                frame = ws.receive_json()
                assert frame["type"] == "dialogue_delta"
                deltas.append(frame["payload"])
                if frame["payload"]["done"]:
                    break

            assert len(deltas) >= 2
            rebuilt = " ".join(d["delta"] for d in deltas if not d["done"])
            assert rebuilt == body["reply"]
            assert deltas[-1]["done"] is True
            assert deltas[-1]["voice_id"] == "bf_emma"

            end = client.post("/api/dialogue/end", json={"session_id": sid})
            assert end.status_code == 200
            assert "How is the clinic today?" in end.json()["summary"]

        # Verify latency p50/p95 metrics exposed
        metrics = client.get("/api/admin/metrics")
        assert metrics.status_code == 200
        m = metrics.json()
        assert "latency_p50_ms" in m and "latency_p95_ms" in m

    with session_mod.get_db() as s:
        convo = s.get(Conversation, sid)
        assert convo is not None and "How is the clinic today?" in (convo.summary or "")
        calls = list(s.scalars(select(LLMCall)))
        assert len(calls) == 1

    get_settings.cache_clear()
