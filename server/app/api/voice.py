from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.dialogue import _resolve_npc
from app.db.models import NPC
from app.db.session import get_db
from app.voice.adapter import VoiceBackendError, voice_adapter

router = APIRouter(prefix="/api/voice", tags=["voice"])


class TTSProxyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=600)
    npc_id: str | None = None
    voice_id: str | None = None
    speaking_rate: float = Field(default=1.0, ge=0.7, le=1.3)


@router.get("/health")
async def voice_health() -> dict:
    status = await voice_adapter.health()
    with get_db() as session:
        npc_count = len(list(session.scalars(select(NPC.id))))
    status["npc_profiles"] = npc_count
    return status


@router.get("/profiles")
def list_voice_profiles() -> dict:
    with get_db() as session:
        npcs = list(session.scalars(select(NPC).order_by(NPC.id)))
        return {
            "profiles": [
                {
                    "npc_id": n.id,
                    "name": n.name,
                    "profession": n.profession,
                    "voice_id": n.voice_id or "am_michael",
                }
                for n in npcs
            ]
        }


@router.post("/stt")
async def voice_stt(request: Request) -> dict:
    wav_bytes = await request.body()
    try:
        return await voice_adapter.transcribe_wav(wav_bytes)
    except VoiceBackendError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.post("/tts")
async def voice_tts(req: TTSProxyRequest) -> Response:
    resolved_voice = req.voice_id or "am_michael"
    resolved_npc_id = req.npc_id or ""
    if req.npc_id:
        with get_db() as session:
            npc = _resolve_npc(session, req.npc_id)
            if npc is not None:
                resolved_npc_id = npc.id
                if not req.voice_id and npc.voice_id:
                    resolved_voice = npc.voice_id

    try:
        audio = await voice_adapter.synthesize(
            text=req.text,
            voice_id=resolved_voice,
            npc_id=resolved_npc_id,
            speaking_rate=req.speaking_rate,
        )
    except VoiceBackendError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    return Response(
        content=audio.wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Provider": audio.provider,
            "X-Voice-Id": audio.voice_id,
            "X-Cache": audio.cache_status,
        },
    )
