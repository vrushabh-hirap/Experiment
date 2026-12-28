from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse
from sqlalchemy import func, select

from app.api.admin import verify_admin_token
from app.api.ws import get_ws_client_count
from app.config import get_settings
from app.db.models import Event, LLMCall, Memory, NPC, NPCState, ProviderUsage
from app.db.session import get_db
from app.knowledge.service import KnowledgeService
from app.sim.engine import sim_engine

router = APIRouter(tags=["dashboard"])


def _build_dashboard_payload() -> dict[str, Any]:
    budget = get_settings().llm_config.get("budget", {})
    with get_db() as session:
        clock = sim_engine.clock.get_state(session)
        sim_min = int(clock["sim_min"])
        day_index = sim_min // 1440
        day_start, day_end = day_index * 1440, (day_index + 1) * 1440

        total_calls = int(session.scalar(select(func.count()).select_from(LLMCall)) or 0)
        responded = int(
            session.scalar(
                select(func.count()).select_from(LLMCall).where(LLMCall.completion_tokens > 0)
            )
            or 0
        )
        schema_ok = int(
            session.scalar(
                select(func.count()).select_from(LLMCall).where(
                    LLMCall.completion_tokens > 0, LLMCall.schema_ok == 1
                )
            )
            or 0
        )
        day_tokens = int(
            session.scalar(
                select(
                    func.coalesce(
                        func.sum(
                            func.coalesce(LLMCall.prompt_tokens, 0)
                            + func.coalesce(LLMCall.completion_tokens, 0)
                        ),
                        0,
                    )
                ).where(LLMCall.sim_min >= day_start, LLMCall.sim_min < day_end)
            )
            or 0
        )
        max_tokens = int(budget.get("max_cloud_tokens_per_sim_day", 250000))

        providers = [
            {
                "provider": r.provider,
                "model": r.model,
                "requests": int(r.requests or 0),
                "tokens_in": int(r.tokens_in or 0),
                "tokens_out": int(r.tokens_out or 0),
                "cooldown_until": r.cooldown_until,
            }
            for r in session.scalars(select(ProviderUsage))
        ]

        npc_map = {n.id: n for n in session.scalars(select(NPC))}
        npcs = [
            {
                "id": st.npc_id,
                "name": npc_map[st.npc_id].name if st.npc_id in npc_map else st.npc_id,
                "profession": npc_map[st.npc_id].profession if st.npc_id in npc_map else "",
                "place_id": st.place_id,
                "activity": st.activity,
                "mood": st.mood,
                "current_goal": st.current_goal,
                "memories": int(
                    session.scalar(
                        select(func.count()).select_from(Memory).where(Memory.npc_id == st.npc_id)
                    )
                    or 0
                ),
            }
            for st in session.scalars(select(NPCState).order_by(NPCState.npc_id))
        ]

        events = [
            {
                "id": ev.id,
                "sim_time_text": ev.sim_time_text,
                "type": ev.type,
                "description": ev.description,
                "result": ev.result,
            }
            for ev in session.scalars(select(Event).order_by(Event.id.desc()).limit(25))
        ]

        errors = [
            {
                "id": c.id,
                "provider": c.provider,
                "npc_id": c.npc_id,
                "error": c.error,
                "sim_min": c.sim_min,
            }
            for c in session.scalars(
                select(LLMCall)
                .where(LLMCall.error.is_not(None))
                .order_by(LLMCall.id.desc())
                .limit(15)
            )
        ]

        rumor_stats = KnowledgeService().get_rumor_stats(session)

    return {
        "clock": clock,
        "queue_len": sim_engine.scheduler.queue_len(),
        "ws_clients": get_ws_client_count(),
        "llm_calls": total_calls,
        "schema_validity_rate": round(schema_ok / responded, 4) if responded else 1.0,
        "tokens_sim_day": day_tokens,
        "budget_tokens_remaining": max(0, max_tokens - day_tokens),
        "budget_tokens_limit": max_tokens,
        "providers": providers,
        "npcs": npcs,
        "rumors": rumor_stats,
        "events": events,
        "recent_errors": errors,
    }


@router.get("/api/dashboard/data", dependencies=[Depends(verify_admin_token)])
def dashboard_data() -> dict[str, Any]:
    return _build_dashboard_payload()


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard_html() -> str:
    # Serves only the static, data-free UI shell. Operational data lives behind
    # /api/dashboard/data, which enforces the same X-Admin-Token policy as /api/admin.
    # The token is kept strictly in JS memory (never URL, HTML, or browser storage).
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Mohalla Society Dashboard</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }
    h1 { margin: 0 0 12px; font-size: 22px; }
    h2 { margin: 18px 0 8px; font-size: 16px; color: #93c5fd; }
    .auth-bar { display: none; align-items: center; gap: 8px; background: #1e293b; border: 1px solid #f59e0b; border-radius: 8px; padding: 12px; margin-bottom: 16px; }
    .auth-bar.visible { display: flex; flex-wrap: wrap; }
    .auth-bar input { background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 6px 10px; min-width: 240px; }
    .auth-bar button { background: #2563eb; color: #fff; border: none; border-radius: 6px; padding: 6px 12px; cursor: pointer; }
    .auth-msg { color: #fbbf24; font-size: 13px; }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 16px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; }
    .label { font-size: 12px; color: #94a3b8; }
    .value { font-size: 20px; font-weight: 600; margin-top: 4px; }
    table { width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; font-size: 13px; }
    th { color: #94a3b8; background: #0f172a; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <h1>Mohalla — Autonomous Society Dashboard</h1>
  <form id="authBar" class="auth-bar" autocomplete="off">
    <label for="tokenInput">Admin Token:</label>
    <input id="tokenInput" type="password" placeholder="Enter X-Admin-Token" autocomplete="off" />
    <button type="submit">Unlock Dashboard</button>
    <span id="authMsg" class="auth-msg">Authentication required to load operational data.</span>
  </form>
  <div id="content">
    <div class="cards" id="cards"></div>
    <h2>Residents (10-NPC Society)</h2>
    <table><thead><tr><th>Name</th><th>Role</th><th>Place</th><th>Activity</th><th>Mood</th><th>Memories</th><th>Current Goal</th></tr></thead><tbody id="npcs"></tbody></table>
    <div class="grid">
      <div>
        <h2>LLM Providers &amp; Budget</h2>
        <table><thead><tr><th>Provider</th><th>Model</th><th>Calls</th><th>Tokens In</th><th>Tokens Out</th></tr></thead><tbody id="providers"></tbody></table>
      </div>
      <div>
        <h2>Recent Errors</h2>
        <table><thead><tr><th>Provider</th><th>NPC</th><th>Error</th></tr></thead><tbody id="errors"></tbody></table>
      </div>
    </div>
    <h2>Recent Events</h2>
    <table><thead><tr><th>Time</th><th>Type</th><th>Description</th><th>Result</th></tr></thead><tbody id="events"></tbody></table>
  </div>
  <script>
    let adminToken = '';

    function esc(v) {
      return String(v ?? '').replace(/[&<>"']/g, c => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
      }[c]));
    }

    function clearDashboard() {
      document.getElementById('cards').innerHTML = '';
      document.getElementById('npcs').innerHTML = '';
      document.getElementById('providers').innerHTML = '';
      document.getElementById('errors').innerHTML = '';
      document.getElementById('events').innerHTML = '';
    }

    function showAuthBar(message) {
      const bar = document.getElementById('authBar');
      bar.classList.add('visible');
      document.getElementById('authMsg').textContent = message || 'Authentication required.';
    }

    function hideAuthBar() {
      document.getElementById('authBar').classList.remove('visible');
    }

    async function refresh() {
      const headers = adminToken ? { 'X-Admin-Token': adminToken } : {};
      const resp = await fetch('/api/dashboard/data', { headers, cache: 'no-store' });
      if (resp.status === 401) {
        adminToken = '';
        clearDashboard();
        showAuthBar('Invalid or missing X-Admin-Token. Enter the token to load data.');
        return;
      }
      if (!resp.ok) {
        showAuthBar('Failed to load dashboard data (HTTP ' + resp.status + ').');
        return;
      }
      hideAuthBar();
      const d = await resp.json();
      document.getElementById('cards').innerHTML = [
        ['Sim Clock', d.clock.sim_time_text + (d.clock.paused ? ' (paused)' : '')],
        ['Queue / WS', `${d.queue_len} / ${d.ws_clients}`],
        ['LLM Calls', d.llm_calls],
        ['Schema Validity', `${(d.schema_validity_rate * 100).toFixed(1)}%`],
        ['Tokens Today', `${d.tokens_sim_day} / ${d.budget_tokens_limit}`],
        ['Beliefs / Hearsay', `${d.rumors.total_beliefs} / ${d.rumors.hearsay_count}`],
      ].map(([l, v]) => `<div class="card"><div class="label">${esc(l)}</div><div class="value">${esc(v)}</div></div>`).join('');
      document.getElementById('npcs').innerHTML = d.npcs.map(n =>
        `<tr><td>${esc(n.name)}</td><td>${esc(n.profession)}</td><td>${esc(n.place_id || '-')}</td><td>${esc(n.activity)}</td><td>${esc(n.mood)}</td><td>${esc(n.memories)}</td><td>${esc(n.current_goal || '-')}</td></tr>`
      ).join('');
      document.getElementById('providers').innerHTML = d.providers.map(p =>
        `<tr><td>${esc(p.provider)}</td><td>${esc(p.model)}</td><td>${esc(p.requests)}</td><td>${esc(p.tokens_in)}</td><td>${esc(p.tokens_out)}</td></tr>`
      ).join('') || '<tr><td colspan="5">No provider usage logged yet.</td></tr>';
      document.getElementById('errors').innerHTML = d.recent_errors.map(e =>
        `<tr><td>${esc(e.provider)}</td><td>${esc(e.npc_id)}</td><td>${esc((e.error || '').slice(0, 120))}</td></tr>`
      ).join('') || '<tr><td colspan="3">No recent errors.</td></tr>';
      document.getElementById('events').innerHTML = d.events.map(ev =>
        `<tr><td>${esc(ev.sim_time_text)}</td><td>${esc(ev.type)}</td><td>${esc(ev.description || '')}</td><td>${esc(ev.result || '')}</td></tr>`
      ).join('') || '<tr><td colspan="4">No events yet.</td></tr>';
    }

    document.getElementById('authBar').addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const input = document.getElementById('tokenInput');
      adminToken = input.value.trim();
      input.value = '';
      await refresh();
    });

    refresh();
    setInterval(refresh, 5000);
  </script>
</body>
</html>
"""
