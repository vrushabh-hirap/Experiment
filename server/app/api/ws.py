from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.db.session import get_db
from app.world.events import event_bus, make_envelope
from app.world.state import world_service

router = APIRouter(tags=["ws"])

_connected_clients: set[WebSocket] = set()


def get_ws_client_count() -> int:
    return len(_connected_clients)


async def _broadcast_to_ws(envelope: dict[str, Any]) -> None:
    if not _connected_clients:
        return
    dead: list[WebSocket] = []
    for ws in list(_connected_clients):
        try:
            await ws.send_json(envelope)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _connected_clients.discard(ws)


event_bus.subscribe(_broadcast_to_ws)


@router.websocket("/ws/world")
async def world_websocket(ws: WebSocket) -> None:
    await ws.accept()
    _connected_clients.add(ws)
    try:
        with get_db() as session:
            snapshot = world_service.get_snapshot(session)
        await ws.send_json(make_envelope("snapshot", snapshot))

        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_json(make_envelope("error", {"code": "invalid_json", "message": "Malformed JSON frame."}))
                continue
            if not isinstance(msg, dict):
                await ws.send_json(make_envelope("error", {"code": "invalid_frame", "message": "Frame must be a JSON object."}))
                continue
            msg_type = str(msg.get("type", ""))
            payload = msg.get("payload")
            if payload is not None and not isinstance(payload, dict):
                await ws.send_json(make_envelope("error", {"code": "invalid_payload", "message": "Payload must be a JSON object."}))
                continue

            if msg_type == "ping":
                await ws.send_json(make_envelope("pong", {}))
            elif msg_type == "player_move":
                await ws.send_json(make_envelope("ack", {"type": "player_move", "ok": True}))
            elif msg_type == "npc_sync":
                # Server owns canonical NPC state; clients may not mutate NPC positions.
                await ws.send_json(
                    make_envelope(
                        "error",
                        {
                            "code": "server_owns_state",
                            "message": "Clients cannot directly set NPC state.",
                        },
                    )
                )
    except WebSocketDisconnect:
        pass
    except asyncio.CancelledError:
        pass
    finally:
        _connected_clients.discard(ws)
