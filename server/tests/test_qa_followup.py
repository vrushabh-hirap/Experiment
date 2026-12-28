from __future__ import annotations

import json
import os
import re
import subprocess
import time

import httpx
from fastapi.testclient import TestClient

from app.config import SERVER_ROOT, get_settings
from app.db.fts import ensure_fts
from app.db.models import Base, Event, LLMCall, NPC, NPCState, WorldObject
from app.llm.providers.fake import FakeLLMProvider
from app.llm.router import LLMRouter
from app.brain.loop import NPCBrain
from app.brain.world_adapter import DBWorldAdapter
from app.main import create_app
from app.world.state import WorldService
from scripts.seed_db import seed_session


def _setup_isolated_app(tmp_path, monkeypatch, name: str = "qa_ext.db", admin_token: str = ""):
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


def test_dashboard_auth_enforced_and_dev_mode_preserved(tmp_path, monkeypatch):
    # 1. With ADMIN_TOKEN set: data endpoint rejects missing/wrong token; accepts valid token.
    _setup_isolated_app(tmp_path, monkeypatch, "qa_dash_auth.db", admin_token="top-secret-token")
    with TestClient(create_app()) as client:
        # Static shell loads without sensitive data or embedded token
        shell = client.get("/dashboard")
        assert shell.status_code == 200
        assert "top-secret-token" not in shell.text
        assert "localStorage" not in shell.text
        assert "sessionStorage" not in shell.text
        assert 'id="authBar"' in shell.text

        # Data endpoint is strictly protected
        assert client.get("/api/dashboard/data").status_code == 401
        assert client.get("/api/dashboard/data", headers={"X-Admin-Token": "wrong"}).status_code == 401
        ok = client.get("/api/dashboard/data", headers={"X-Admin-Token": "top-secret-token"})
        assert ok.status_code == 200
        assert len(ok.json()["npcs"]) == 10

        # Existing admin routes remain protected
        assert client.get("/api/admin/metrics").status_code == 401
        assert client.get("/api/admin/metrics", headers={"X-Admin-Token": "top-secret-token"}).status_code == 200

    # 2. Without ADMIN_TOKEN set: dev mode works openly.
    _setup_isolated_app(tmp_path, monkeypatch, "qa_dash_dev.db", admin_token="")
    with TestClient(create_app()) as client:
        assert client.get("/api/dashboard/data").status_code == 200
        assert client.get("/api/admin/metrics").status_code == 200

    get_settings.cache_clear()


def test_dashboard_xss_payloads_are_rendered_as_escaped_text(tmp_path, monkeypatch):
    session_mod = _setup_isolated_app(tmp_path, monkeypatch, "qa_xss.db", admin_token="")
    hostile_name = '<script>alert("name")</script>'
    hostile_goal = '<img src=x onerror="alert(1)">'
    hostile_event = '<svg onload="alert(2)">boom</svg>'
    hostile_err = '<b onmouseover="alert(3)">err</b>'

    with session_mod.get_db() as s:
        npc = s.get(NPC, "sam")
        npc.name = hostile_name
        st = s.get(NPCState, "sam")
        st.current_goal = hostile_goal
        s.add(Event(sim_min=540, sim_time_text="Day 1, 09:00", type="test", description=hostile_event, result="ok"))
        s.add(LLMCall(npc_id="sam", provider="fake", model="m", error=hostile_err, sim_min=540))
        s.commit()

    with TestClient(create_app()) as client:
        html = client.get("/dashboard").text
        payload = client.get("/api/dashboard/data").json()

    match = re.search(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert match is not None
    script_src = match.group(1)

    # Execute the actual dashboard JS against the hostile payload in Node.js.
    harness = r"""
const elements = {};
function el(id) {
  if (!elements[id]) {
    elements[id] = {
      innerHTML: '',
      textContent: '',
      value: '',
      classList: { add() {}, remove() {} },
      addEventListener() {},
    };
  }
  return elements[id];
}
global.document = { getElementById: el };
global.setInterval = () => {};
const payload = JSON.parse(process.argv[1]);
global.fetch = async () => ({ ok: true, status: 200, json: async () => payload });
""" + script_src + r"""
(async () => {
  await new Promise(r => setTimeout(r, 30));
  const out = JSON.stringify({
    cards: elements.cards.innerHTML,
    npcs: elements.npcs.innerHTML,
    providers: elements.providers.innerHTML,
    errors: elements.errors.innerHTML,
    events: elements.events.innerHTML,
  });
  console.log(out);
})();
"""
    proc = subprocess.run(
        ["node", "-e", harness, json.dumps(payload)],
        capture_output=True,
        text=True,
        check=True,
    )
    rendered = json.loads(proc.stdout)
    combined = "\n".join(rendered.values())

    # Raw executable tags/attributes must NOT appear
    assert "<script>" not in combined
    assert "<img " not in combined
    assert "<svg " not in combined
    assert 'onerror="' not in combined
    assert 'onload="' not in combined
    assert 'onmouseover="' not in combined

    # Escaped text MUST appear
    assert "&lt;script&gt;alert(&quot;name&quot;)&lt;/script&gt;" in rendered["npcs"]
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in rendered["npcs"]
    assert "&lt;svg onload=&quot;alert(2)&quot;&gt;boom&lt;/svg&gt;" in rendered["events"]
    assert "&lt;b onmouseover=&quot;alert(3)&quot;&gt;err&lt;/b&gt;" in rendered["errors"]

    get_settings.cache_clear()


def test_phase6_real_process_stop_and_restart_recovery(tmp_path):
    """Start uvicorn on a disposable DB, inject in-flight state, stop, restart, verify recovery."""
    db_path = tmp_path / "restart_e2e.db"
    port = 18091
    env = os.environ.copy()
    env["MOHALLA_DB_PATH"] = str(db_path)
    env["MOHALLA_SIM_LOOP"] = "true"
    env["ADMIN_TOKEN"] = ""

    # Prepare seeded DB with an expired reservation and an in-flight walking plan.
    import sqlalchemy
    from sqlalchemy.orm import sessionmaker

    engine = sqlalchemy.create_engine(f"sqlite:///{db_path}", future=True)
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    with Session() as s:
        seed_session(s)
        from app.db.models import SimMeta
        paused_row = s.get(SimMeta, "paused")
        if paused_row is not None:
            paused_row.value = "true"
        cab = s.get(WorldObject, "medicine_cabinet")
        cab.reserved_by = "doctor_01"
        cab.reserved_until_sim_min = 400
        st = s.get(NPCState, "doctor_01")
        st.activity = "walking"
        st.current_intent = "inspect medicine_cabinet"
        st.current_action_json = json.dumps({
            "target": "medicine_cabinet",
            "place_id": "clinic_room_1",
            "tile_x": 26,
            "tile_y": 11,
        })
        s.commit()
    engine.dispose()

    def _start_and_wait():
        proc = subprocess.Popen(
            [
                str(SERVER_ROOT / ".venv" / "bin" / "uvicorn"),
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=str(SERVER_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 12.0
        while time.time() < deadline:
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=1.0)
                if r.status_code == 200:
                    return proc
            except Exception:
                pass
            time.sleep(0.25)
        proc.terminate()
        raise AssertionError("Server did not become healthy in time")

    # 1. Start process #1 -> should recover expired reservation & in-flight move_to.
    p1 = _start_and_wait()
    try:
        doc = httpx.get(f"http://127.0.0.1:{port}/api/npcs/doctor_01", timeout=5.0).json()
        assert doc["state"]["place_id"] == "clinic_room_1"
        assert (doc["state"]["tile_x"], doc["state"]["tile_y"]) == (26, 11)
        assert doc["state"]["activity"] != "walking"
        snap = httpx.get(f"http://127.0.0.1:{port}/api/world/snapshot", timeout=5.0).json()
        cab_after = next(o for o in snap["objects"] if o["id"] == "medicine_cabinet")
        assert cab_after["reserved_by"] is None
    finally:
        p1.terminate()
        p1.wait(timeout=10)

    # 2. Restart process #2 against the same DB -> state & history persist cleanly.
    p2 = _start_and_wait()
    try:
        h = httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=5.0).json()
        assert h["status"] == "ok" and h["npcs"] == 10
        doc2 = httpx.get(f"http://127.0.0.1:{port}/api/npcs/doctor_01", timeout=5.0).json()
        assert doc2["state"]["place_id"] == "clinic_room_1"
        assert (doc2["state"]["tile_x"], doc2["state"]["tile_y"]) == (26, 11)
    finally:
        p2.terminate()
        p2.wait(timeout=10)


async def test_phase5_ten_npc_behavior_probes(tmp_path):
    """Behavior probe for ALL 10 NPCs: prompt contains unique identity/role/traits and replies stay grounded."""
    import sqlalchemy
    from sqlalchemy.orm import sessionmaker

    engine = sqlalchemy.create_engine(f"sqlite:///{tmp_path / 'probes.db'}", future=True)
    Base.metadata.create_all(engine)
    ensure_fts(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = Session()
    seed_session(session)

    npcs = list(session.query(NPC).order_by(NPC.id))
    assert len(npcs) == 10

    seen_prompts: dict[str, str] = {}

    def _probe_handler(messages: list[dict[str, str]]) -> str:
        prompt = messages[-1]["content"]
        name_match = re.search(r"^Name:\s*(.+)$", prompt, re.M)
        prof_match = re.search(r"^Profession:\s*(.+)$", prompt, re.M)
        name = name_match.group(1).strip() if name_match else "NPC"
        prof = prof_match.group(1).strip() if prof_match else "resident"
        seen_prompts[name] = prompt
        return json.dumps({
            "reply": f"I am {name}, working as Amberbrook's {prof}.",
            "mood": "calm",
            "action": None,
        })

    fake = FakeLLMProvider(name="fake", model="probe-v1", tier=2, handler=_probe_handler)
    brain = NPCBrain(
        LLMRouter(providers={"fake": fake}, routing={"dialogue": ["fake"]}),
        world_adapter=DBWorldAdapter(WorldService()),
    )

    for npc in npcs:
        out = await brain.reply_to_player(
            session,
            npc_id=npc.id,
            player_message="Who are you and what is your role in Amberbrook?",
            recent_turns=[],
            sim_min=540,
        )
        assert not out.used_fallback
        assert npc.name in out.reply
        assert npc.profession in out.reply
        prompt = seen_prompts[npc.name]
        assert npc.speech_style in prompt
        traits = json.loads(npc.traits_json)
        for trait_key in traits:
            assert trait_key in prompt

    assert len(seen_prompts) == 10
    session.close()
    engine.dispose()
