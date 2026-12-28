from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from app.config import get_settings


class VoiceBackendError(Exception):
    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class TTSAudio:
    wav_bytes: bytes
    provider: str
    voice_id: str
    cache_status: str


class VoiceAdapter:
    """Adapter around the local voice backend (Kokoro TTS + faster-whisper STT)."""

    def __init__(self, base_url: str | None = None, timeout_sec: float = 15.0) -> None:
        self._explicit_base_url = base_url
        self.timeout_sec = timeout_sec

    @property
    def base_url(self) -> str:
        raw = self._explicit_base_url or get_settings().voice_backend_url
        return raw.rstrip("/")

    async def health(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(f"{self.base_url}/health")
            if resp.status_code != 200:
                return {
                    "reachable": True,
                    "ok": False,
                    "base_url": self.base_url,
                    "status_code": resp.status_code,
                }
            data = resp.json()
            data["reachable"] = True
            data["base_url"] = self.base_url
            return data
        except Exception as exc:
            return {
                "reachable": False,
                "ok": False,
                "base_url": self.base_url,
                "error": str(exc),
            }

    async def transcribe_wav(self, wav_bytes: bytes) -> dict[str, Any]:
        max_bytes = 10 * 1024 * 1024  # 10 MB cap
        if len(wav_bytes) > max_bytes:
            raise VoiceBackendError("Audio payload exceeds 10 MB limit.", status_code=413)
        if not wav_bytes or len(wav_bytes) < 44:
            raise VoiceBackendError("Empty or invalid WAV audio received.", status_code=400)
        if wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
            raise VoiceBackendError("Unsupported audio format; expected RIFF/WAVE.", status_code=400)
        try:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                resp = await client.post(
                    f"{self.base_url}/stt",
                    content=wav_bytes,
                    headers={"Content-Type": "audio/wav"},
                )
        except httpx.TimeoutException as exc:
            raise VoiceBackendError(f"STT backend timed out: {exc}", status_code=504) from exc
        except httpx.RequestError as exc:
            raise VoiceBackendError(f"STT backend unreachable at {self.base_url}: {exc}", status_code=503) from exc

        if resp.status_code != 200:
            detail = resp.text[:240]
            try:
                detail = str(resp.json().get("detail", detail))
            except Exception:
                pass
            raise VoiceBackendError(detail, status_code=resp.status_code)
        return resp.json()

    async def synthesize(
        self,
        *,
        text: str,
        voice_id: str,
        npc_id: str = "",
        speaking_rate: float = 1.0,
    ) -> TTSAudio:
        clean = text.strip()
        if not clean:
            raise VoiceBackendError("Text must not be empty.", status_code=400)
        payload = {
            "text": clean,
            "voice_id": npc_id or voice_id,
            "provider_voice_name": voice_id,
            "speaking_rate": speaking_rate,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                resp = await client.post(f"{self.base_url}/tts", json=payload)
        except httpx.TimeoutException as exc:
            raise VoiceBackendError(f"TTS backend timed out: {exc}", status_code=504) from exc
        except httpx.RequestError as exc:
            raise VoiceBackendError(f"TTS backend unreachable at {self.base_url}: {exc}", status_code=503) from exc

        if resp.status_code != 200:
            detail = resp.text[:240]
            try:
                detail = str(resp.json().get("detail", detail))
            except Exception:
                pass
            raise VoiceBackendError(detail, status_code=resp.status_code)

        return TTSAudio(
            wav_bytes=resp.content,
            provider=resp.headers.get("X-Provider", "unknown"),
            voice_id=resp.headers.get("X-Voice-Id", voice_id),
            cache_status=resp.headers.get("X-Cache", "UNKNOWN"),
        )


voice_adapter = VoiceAdapter()
