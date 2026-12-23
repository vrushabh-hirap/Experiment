from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select

from app.api.dialogue import router as dialogue_router
from app.config import get_settings
from app.db.models import NPC, SimMeta
from app.db.session import check_db_health, get_db, get_engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Mohalla World Server",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(dialogue_router)

    @app.get("/api/health")
    def health() -> dict:
        db_status = check_db_health()
        sim_min = 0
        npc_count = 0
        if db_status.get("ok"):
            try:
                with get_db() as session:
                    row = session.get(SimMeta, "sim_min")
                    if row and row.value is not None:
                        sim_min = int(row.value)
                    npc_count = int(session.scalar(select(func.count()).select_from(NPC)) or 0)
            except Exception as exc:
                db_status = {
                    "ok": False,
                    "schema_ready": False,
                    "error": str(exc),
                }
        seeded = bool(db_status.get("ok")) and npc_count > 0
        return {
            "status": "ok" if seeded else "degraded",
            "env": settings.mohalla_env,
            "db": db_status,
            "seeded": seeded,
            "npcs": npc_count,
            "sim_min": sim_min,
            "ws_clients": 0,
            "queue_len": 0,
        }

    return app


app = create_app()
