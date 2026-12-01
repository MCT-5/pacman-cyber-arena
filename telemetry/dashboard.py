"""Real-time Cyber-Arena Flask + SSE + HTML5 Canvas telemetry dashboard."""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from collections.abc import Iterator
from typing import Any

from flask import Flask, Response, request

from core.contracts import (
    GameConfig,
    MatchSummary,
    StaticMazeLayout,
    TelemetrySinkProtocol,
    TelemetryTick,
    to_json_dict,
)

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Pacman Market Survival: Cyber-Arena</title>
  <style>
    :root {
      --bg: #070b12;
      --panel: #0f1624;
      --panel-alt: #151f32;
      --border: #23324d;
      --text: #e6edf7;
      --muted: #8ea0bd;
      --cyan: #00f5d4;
      --magenta: #ff2e63;
      --gold: #fee440;
      --lime: #39ff14;
      --violet: #9b5de5;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", Roboto, Consolas, monospace;
      background: radial-gradient(circle at top, #10192b 0%, var(--bg) 65%);
      color: var(--text);
      min-height: 100vh;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 18px;
      border-bottom: 1px solid var(--border);
      background: rgba(15, 22, 36, 0.92);
    }
    .title {
      font-size: 1.1rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      color: var(--cyan);
      text-transform: uppercase;
    }
    .meta-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 0.85rem;
      color: var(--muted);
    }
    .meta-bar strong { color: var(--text); }
    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    button, select {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 11px;
      font-size: 0.84rem;
      cursor: pointer;
    }
    button:hover, select:hover { border-color: var(--cyan); }
    button.active {
      background: rgba(0, 245, 212, 0.16);
      border-color: var(--cyan);
      color: var(--cyan);
    }
    .layout-grid {
      display: grid;
      grid-template-columns: minmax(340px, 1.35fr) minmax(320px, 1fr);
      gap: 14px;
      padding: 14px 18px;
    }
    @media (max-width: 1024px) {
      .layout-grid { grid-template-columns: 1fr; }
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    .panel h2 {
      margin: 0 0 10px 0;
      font-size: 0.92rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--cyan);
      border-bottom: 1px solid var(--border);
      padding-bottom: 6px;
    }
    .canvas-wrap {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 8px;
    }
    canvas {
      max-width: 100%;
      background: #05080f;
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 0.78rem;
      color: var(--muted);
    }
    .side-stack {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.8rem;
    }
    th, td {
      text-align: left;
      padding: 5px 6px;
      border-bottom: 1px solid rgba(35, 50, 77, 0.65);
    }
    th { color: var(--muted); font-weight: 600; }
    .badge {
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 0.74rem;
      background: var(--panel-alt);
      border: 1px solid var(--border);
    }
    .trace-card {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      margin-bottom: 8px;
      font-size: 0.8rem;
    }
    .trace-header {
      display: flex;
      justify-content: space-between;
      margin-bottom: 6px;
      font-weight: 600;
    }
    .trace-step {
      padding: 4px 6px;
      margin: 3px 0;
      border-left: 3px solid var(--violet);
      background: rgba(7, 11, 18, 0.55);
      font-family: Consolas, monospace;
      font-size: 0.76rem;
    }
    .muted { color: var(--muted); font-size: 0.82rem; }
  </style>
</head>
<body>
  <header>
    <div class="title">Pacman Market Survival // Cyber-Arena</div>
    <div class="meta-bar">
      <span>Match: <strong id="meta-match">-</strong></span>
      <span>Turn: <strong id="meta-turn">0</strong></span>
      <span>Supply: <strong id="meta-supply">0.0</strong></span>
      <span>Coins Left: <strong id="meta-coins">0</strong></span>
      <span>Status: <strong id="meta-status">RUNNING</strong></span>
    </div>
    <div class="controls">
      <button id="btn-pause" type="button">Pause</button>
      <button id="btn-resume" type="button" class="active">Resume</button>
      <label class="muted">Speed
        <select id="sel-speed">
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
          <option value="5">5x</option>
          <option value="10">10x</option>
        </select>
      </label>
      <label class="muted">Fog Focus
        <select id="sel-focus">
          <option value="all">All (Global)</option>
        </select>
      </label>
    </div>
  </header>

  <main class="layout-grid">
    <section class="panel">
      <h2>Tactical Maze &amp; Pathing View</h2>
      <div class="canvas-wrap">
        <canvas id="arena-canvas" width="640" height="480"></canvas>
        <div class="legend">
          <span>&#9632; Wall</span>
          <span style="color: var(--gold);">&#9679; Coin / Bribe Path</span>
          <span style="color: var(--cyan);">&#9679; Pacman &amp; A*/Minimax Path</span>
          <span style="color: var(--magenta);">&#9679; Chase Ghost</span>
          <span style="color: #4ea8de;">&#9679; Scared Ghost</span>
        </div>
      </div>
    </section>

    <section class="side-stack">
      <div class="panel">
        <h2>Agent Telemetry</h2>
        <table>
          <thead>
            <tr>
              <th>Agent</th><th>Profile</th><th>Wallet</th><th>Lives</th><th>Score</th><th>Decision</th>
            </tr>
          </thead>
          <tbody id="agents-tbody">
            <tr><td colspan="6" class="muted">Waiting for telemetry ticks...</td></tr>
          </tbody>
        </table>
      </div>

      <div class="panel">
        <h2>Live Auction Order Book</h2>
        <div id="order-book" class="muted">No active auction on this tick.</div>
      </div>

      <div class="panel">
        <h2>ID3 Decision Tree Trace</h2>
        <div id="id3-panel" class="muted">Waiting for agent decision traces...</div>
      </div>
    </section>
  </main>

  <script>
    const state = {
      layout: null,
      tick: null,
      summary: null,
      controls: { paused: false, speed: 1.0, focus_agent_id: null },
    };

    const PROFILE_COLORS = {
      PREDATOR: "#ff2e63",
      SPECULATOR: "#00f5d4",
      SURVIVOR: "#fee440",
      BALANCED: "#9b5de5",
    };

    function posKey(pos) {
      return `${pos.row},${pos.col}`;
    }

    async function sendControl(action, value = null) {
      const res = await fetch("/api/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, value }),
      });
      if (res.ok) {
        const data = await res.json();
        state.controls = data.controls;
        syncControlUI();
        renderAll();
      }
    }

    function syncControlUI() {
      const pauseBtn = document.getElementById("btn-pause");
      const resumeBtn = document.getElementById("btn-resume");
      const statusEl = document.getElementById("meta-status");
      pauseBtn.classList.toggle("active", Boolean(state.controls.paused));
      resumeBtn.classList.toggle("active", !state.controls.paused);
      statusEl.textContent = state.controls.paused ? "PAUSED" : "RUNNING";

      const speedSel = document.getElementById("sel-speed");
      const speedVal = String(state.controls.speed);
      if ([...speedSel.options].some(o => o.value === speedVal)) {
        speedSel.value = speedVal;
      }

      const focusSel = document.getElementById("sel-focus");
      const known = new Set(["all"]);
      if (state.tick && Array.isArray(state.tick.agents)) {
        for (const a of state.tick.agents) {
          known.add(a.agent_id);
          if (![...focusSel.options].some(o => o.value === a.agent_id)) {
            const opt = document.createElement("option");
            opt.value = a.agent_id;
            opt.textContent = `Fog: ${a.agent_id}`;
            focusSel.appendChild(opt);
          }
        }
      }
      focusSel.value = state.controls.focus_agent_id || "all";
    }

    function renderMaze() {
      const canvas = document.getElementById("arena-canvas");
      const ctx = canvas.getContext("2d");
      const layout = state.layout;
      const tick = state.tick;

      ctx.fillStyle = "#05080f";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      if (!layout || !layout.walls || layout.walls.length === 0) {
        ctx.fillStyle = "#8ea0bd";
        ctx.font = "14px monospace";
        ctx.fillText("Waiting for StaticMazeLayout...", 24, 40);
        return;
      }

      const rows = layout.height;
      const cols = layout.width;
      const tileSize = Math.max(12, Math.min(36, Math.floor(Math.min(720 / cols, 520 / rows))));
      const targetW = cols * tileSize;
      const targetH = rows * tileSize;
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      let fogSet = null;
      const focusId = state.controls.focus_agent_id;
      if (focusId && tick && tick.agents) {
        const focused = tick.agents.find(a => a.agent_id === focusId);
        if (focused && Array.isArray(focused.visible_tiles)) {
          fogSet = new Set(focused.visible_tiles.map(posKey));
        }
      }

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const isWall = layout.walls[r][c];
          const x = c * tileSize;
          const y = r * tileSize;
          ctx.fillStyle = isWall ? "#1a263b" : "#0a101c";
          ctx.fillRect(x, y, tileSize, tileSize);
          ctx.strokeStyle = "rgba(35, 50, 77, 0.25)";
          ctx.strokeRect(x, y, tileSize, tileSize);
        }
      }

      if (Array.isArray(layout.initial_coins)) {
        for (const coin of layout.initial_coins) {
          if (fogSet && !fogSet.has(posKey(coin))) continue;
          ctx.fillStyle = "#fee440";
          ctx.beginPath();
          ctx.arc((coin.col + 0.5) * tileSize, (coin.row + 0.5) * tileSize, Math.max(2, tileSize * 0.14), 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (fogSet) {
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            if (!layout.walls[r][c] && !fogSet.has(`${r},${c}`)) {
              ctx.fillStyle = "rgba(3, 6, 12, 0.72)";
              ctx.fillRect(c * tileSize, r * tileSize, tileSize, tileSize);
            }
          }
        }
      }

      if (!tick) return;

      // Planned A* / Minimax paths
      for (const agent of tick.agents || []) {
        if (!agent.alive || !Array.isArray(agent.planned_path) || agent.planned_path.length === 0) continue;
        if (focusId && agent.agent_id !== focusId && fogSet && !fogSet.has(posKey(agent.position))) continue;
        ctx.save();
        ctx.strokeStyle = PROFILE_COLORS[agent.profile] || "#00f5d4";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo((agent.position.col + 0.5) * tileSize, (agent.position.row + 0.5) * tileSize);
        for (const step of agent.planned_path) {
          ctx.lineTo((step.col + 0.5) * tileSize, (step.row + 0.5) * tileSize);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Bribed ghost paths
      for (const ghost of tick.ghosts || []) {
        if (!Array.isArray(ghost.bribe_path) || ghost.bribe_path.length === 0) continue;
        ctx.save();
        ctx.strokeStyle = "#fee440";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo((ghost.position.col + 0.5) * tileSize, (ghost.position.row + 0.5) * tileSize);
        for (const step of ghost.bribe_path) {
          ctx.lineTo((step.col + 0.5) * tileSize, (step.row + 0.5) * tileSize);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Ghosts
      for (const ghost of tick.ghosts || []) {
        if (fogSet && !fogSet.has(posKey(ghost.position))) continue;
        const cx = (ghost.position.col + 0.5) * tileSize;
        const cy = (ghost.position.row + 0.5) * tileSize;
        const r = tileSize * 0.34;
        ctx.fillStyle = ghost.mode === "BRIBED" ? "#fee440" : (ghost.frightened ? "#4ea8de" : "#ff2e63");
        ctx.beginPath();
        ctx.arc(cx, cy, r, Math.PI, 0);
        ctx.lineTo(cx + r, cy + r);
        ctx.lineTo(cx - r, cy + r);
        ctx.closePath();
        ctx.fill();
      }

      // Pacman agents
      for (const agent of tick.agents || []) {
        if (!agent.alive) continue;
        if (fogSet && agent.agent_id !== focusId && !fogSet.has(posKey(agent.position))) continue;
        const cx = (agent.position.col + 0.5) * tileSize;
        const cy = (agent.position.row + 0.5) * tileSize;
        const r = tileSize * 0.36;
        const color = PROFILE_COLORS[agent.profile] || "#00f5d4";

        if (agent.power_pellet_turns > 0 || agent.grace_shield_turns > 0) {
          ctx.strokeStyle = agent.power_pellet_turns > 0 ? "#39ff14" : "#00f5d4";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cx, cy, r + 3, 0, Math.PI * 2);
          ctx.stroke();
        }

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0.25, Math.PI * 2 - 0.25);
        ctx.lineTo(cx, cy);
        ctx.closePath();
        ctx.fill();

        ctx.fillStyle = "#e6edf7";
        ctx.font = "10px monospace";
        ctx.fillText(agent.agent_id, cx - r, cy - r - 2);
      }
    }

    function renderPanels() {
      const tick = state.tick;
      if (!tick) return;

      document.getElementById("meta-match").textContent = tick.match_id || "-";
      document.getElementById("meta-turn").textContent = String(tick.turn ?? 0);
      document.getElementById("meta-supply").textContent = Number(tick.total_money_supply ?? 0).toFixed(2);
      document.getElementById("meta-coins").textContent = String(tick.remaining_coins ?? 0);

      const tbody = document.getElementById("agents-tbody");
      tbody.innerHTML = "";
      for (const a of tick.agents || []) {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><strong>${a.agent_id}</strong>${a.alive ? "" : " (DEAD)"}</td>
          <td><span class="badge" style="color:${PROFILE_COLORS[a.profile] || '#fff'}">${a.profile}</span></td>
          <td>${Number(a.wallet).toFixed(1)}</td>
          <td>${a.lives}</td>
          <td>${Number(a.score).toFixed(1)}</td>
          <td>${a.decision_class}</td>
        `;
        tbody.appendChild(tr);
      }

      const obEl = document.getElementById("order-book");
      const ob = tick.auction_order_book;
      if (!ob) {
        obEl.innerHTML = '<span class="muted">No active auction on this tick.</span>';
      } else {
        const bidsHtml = (ob.bids || []).map(b =>
          `<li>${b.agent_id}: <strong>${Number(b.amount).toFixed(2)}</strong>${b.accept_dutch ? " (ACCEPT)" : ""}</li>`
        ).join("") || '<li class="muted">No bids submitted</li>';
        const resHtml = ob.result
          ? `<div>Winner: <strong>${ob.result.winner_id || "NONE"}</strong> @ <strong>${Number(ob.result.clearing_price).toFixed(2)}</strong></div>`
          : "";
        obEl.innerHTML = `
          <div><strong>${ob.auction_type}</strong> // ${ob.item_type} <span class="badge">${ob.status}</span></div>
          <div class="muted">Reserve: ${Number(ob.reserve_price).toFixed(2)} | Current: ${Number(ob.current_price).toFixed(2)}</div>
          ${resHtml}
          <ul style="margin:6px 0 0 18px; padding:0;">${bidsHtml}</ul>
        `;
      }

      const id3El = document.getElementById("id3-panel");
      const traces = (tick.agents || []).filter(a => a.id3_trace);
      if (traces.length === 0) {
        id3El.innerHTML = '<span class="muted">No ID3DecisionTrace emitted on this tick.</span>';
      } else {
        id3El.innerHTML = traces.map(a => {
          const t = a.id3_trace;
          const stepsHtml = (t.steps || []).map(s =>
            `<div class="trace-step">#${s.node_id} ${s.attribute} ${s.operator} ${s.split_value} (obs=${s.observed_value}) -> <strong>${s.branch_taken}</strong> [H=${Number(s.entropy).toFixed(3)}, IG=${Number(s.info_gain).toFixed(3)}, n=${s.samples}]</div>`
          ).join("") || '<div class="muted">Direct leaf prediction</div>';
          return `
            <div class="trace-card">
              <div class="trace-header">
                <span>${a.agent_id} (${t.profile} gen ${t.generation})</span>
                <span style="color:var(--cyan)">${t.predicted_class} (${(Number(t.confidence) * 100).toFixed(0)}%)</span>
              </div>
              ${stepsHtml}
            </div>
          `;
        }).join("");
      }
    }

    function renderAll() {
      syncControlUI();
      renderMaze();
      renderPanels();
    }

    async function loadInitialState() {
      const res = await fetch("/api/state");
      if (!res.ok) return;
      const data = await res.json();
      state.layout = data.layout;
      state.tick = data.tick;
      state.summary = data.summary;
      if (data.controls) state.controls = data.controls;
      renderAll();
    }

    function connectStream() {
      const evtSource = new EventSource("/api/stream");
      evtSource.onmessage = (event) => {
        if (!event.data || event.data === "null") return;
        const tick = JSON.parse(event.data);
        if (tick && (!state.layout || (state.tick && state.tick.match_id !== tick.match_id))) {
          loadInitialState();
        }
        state.tick = tick;
        renderAll();
      };
    }

    document.getElementById("btn-pause").addEventListener("click", () => sendControl("pause"));
    document.getElementById("btn-resume").addEventListener("click", () => sendControl("resume"));
    document.getElementById("sel-speed").addEventListener("change", (e) => sendControl("speed", Number(e.target.value)));
    document.getElementById("sel-focus").addEventListener("change", (e) => sendControl("focus", e.target.value));

    loadInitialState().then(connectStream);
  </script>
</body>
</html>
"""


class DashboardServer:
    """Thread-safe Flask + SSE real-time telemetry sink implementing ``TelemetrySinkProtocol``."""

    def __init__(self, max_stream_buffer: int = 256) -> None:
        if isinstance(max_stream_buffer, bool) or not isinstance(max_stream_buffer, int):
            raise TypeError("max_stream_buffer must be an integer")
        if max_stream_buffer < 1:
            raise ValueError(f"max_stream_buffer must be >= 1, got {max_stream_buffer}")

        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._match_id: str | None = None
        self._layout: StaticMazeLayout | None = None
        self._config: GameConfig | None = None
        self._latest_tick: TelemetryTick | None = None
        self._summary: MatchSummary | None = None
        self._stream_frames: deque[tuple[int, dict[str, Any]]] = deque(maxlen=max_stream_buffer)
        self._seq: int = 0
        self._controls: dict[str, Any] = {
            "paused": False,
            "speed": 1.0,
            "focus_agent_id": None,
        }
        self._server_thread: threading.Thread | None = None

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return bool(self._controls["paused"])

    @property
    def playback_speed(self) -> float:
        with self._lock:
            return float(self._controls["speed"])

    @property
    def focus_agent_id(self) -> str | None:
        with self._lock:
            val = self._controls["focus_agent_id"]
            return str(val) if val is not None else None

    def get_controls(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._controls)

    def on_match_start(
        self,
        match_id: str,
        layout: StaticMazeLayout,
        config: GameConfig,
    ) -> None:
        with self._condition:
            self._match_id = match_id
            self._layout = layout
            self._config = config
            self._latest_tick = None
            self._summary = None
            self._condition.notify_all()

    def on_tick(self, tick: TelemetryTick) -> None:
        serialized = to_json_dict(tick)
        with self._condition:
            self._latest_tick = tick
            self._seq += 1
            self._stream_frames.append((self._seq, serialized))
            self._condition.notify_all()

    def on_match_end(self, summary: MatchSummary) -> None:
        with self._condition:
            self._summary = summary
            self._condition.notify_all()

    def _build_state_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "match_id": self._match_id,
                "layout": to_json_dict(self._layout) if self._layout is not None else None,
                "config": to_json_dict(self._config) if self._config is not None else None,
                "tick": to_json_dict(self._latest_tick) if self._latest_tick is not None else None,
                "summary": to_json_dict(self._summary) if self._summary is not None else None,
                "controls": dict(self._controls),
            }

    def _apply_control(self, payload: dict[str, Any]) -> tuple[bool, str]:
        action = payload.get("action")
        value = payload.get("value")

        with self._lock:
            if action == "pause":
                self._controls["paused"] = True
                return True, ""
            if action == "resume":
                self._controls["paused"] = False
                return True, ""
            if action == "speed":
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    return False, "speed value must be a positive finite number"
                speed_val = float(value)
                if not math.isfinite(speed_val) or speed_val <= 0.0:
                    return False, "speed value must be > 0 and finite"
                self._controls["speed"] = speed_val
                return True, ""
            if action == "focus":
                if value is None:
                    self._controls["focus_agent_id"] = None
                    return True, ""
                if isinstance(value, str):
                    cleaned = value.strip()
                    self._controls["focus_agent_id"] = (
                        None if cleaned.lower() in ("", "all") else cleaned
                    )
                    return True, ""
                return False, "focus value must be a string or null"
            return False, f"Unknown control action: {action!r}"

    def _stream_generator(
        self,
        *,
        once: bool,
        max_events: int | None,
    ) -> Iterator[str]:
        if once:
            with self._lock:
                frame = self._stream_frames[-1][1] if self._stream_frames else None
            yield f"data: {json.dumps(frame)}\n\n"
            return

        emitted = 0
        with self._lock:
            last_seq = max(0, self._seq - 1)

        while max_events is None or emitted < max_events:
            pending: list[tuple[int, dict[str, Any]]] = []
            with self._condition:
                pending = [item for item in self._stream_frames if item[0] > last_seq]
                if not pending:
                    self._condition.wait(timeout=0.5)
                    pending = [item for item in self._stream_frames if item[0] > last_seq]

            if not pending:
                yield ": keepalive\n\n"
                continue

            for seq, frame in pending:
                last_seq = seq
                yield f"data: {json.dumps(frame)}\n\n"
                emitted += 1
                if max_events is not None and emitted >= max_events:
                    return

    def create_app(self) -> Flask:
        """Create and return the configured Flask application instance."""
        app = Flask(__name__)

        @app.get("/")
        def index() -> Response:
            return Response(_DASHBOARD_HTML, status=200, mimetype="text/html")

        @app.get("/api/state")
        def api_state() -> Response:
            payload = self._build_state_payload()
            return Response(
                json.dumps(payload),
                status=200,
                mimetype="application/json",
            )

        @app.get("/api/stream")
        def api_stream() -> Response:
            once = request.args.get("once", "").strip().lower() in ("1", "true", "yes")
            max_events_raw = request.args.get("max_events")
            max_events: int | None = None
            if max_events_raw is not None:
                try:
                    parsed = int(max_events_raw)
                except ValueError:
                    return Response(
                        json.dumps({"error": "max_events must be an integer"}),
                        status=400,
                        mimetype="application/json",
                    )
                if parsed < 1:
                    return Response(
                        json.dumps({"error": "max_events must be >= 1"}),
                        status=400,
                        mimetype="application/json",
                    )
                max_events = parsed

            return Response(
                self._stream_generator(once=once, max_events=max_events),
                status=200,
                mimetype="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        @app.post("/api/control")
        def api_control() -> Response:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                return Response(
                    json.dumps({"error": "Request body must be a JSON object"}),
                    status=400,
                    mimetype="application/json",
                )
            ok, err = self._apply_control(payload)
            if not ok:
                return Response(
                    json.dumps({"error": err}),
                    status=400,
                    mimetype="application/json",
                )
            return Response(
                json.dumps({"status": "ok", "controls": self.get_controls()}),
                status=200,
                mimetype="application/json",
            )

        return app

    def start_background(
        self,
        host: str = "127.0.0.1",
        port: int = 5000,
    ) -> threading.Thread:
        """Start the Flask dashboard server on a daemon thread without blocking."""
        app = self.create_app()

        def _serve() -> None:
            app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)

        thread = threading.Thread(
            target=_serve,
            name="cyber-arena-dashboard",
            daemon=True,
        )
        thread.start()
        self._server_thread = thread
        return thread


def _assert_protocol_conformance() -> None:
    assert issubclass(DashboardServer, TelemetrySinkProtocol)
