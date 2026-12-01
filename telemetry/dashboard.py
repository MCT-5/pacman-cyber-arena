"""Real-time Cyber-Arena Flask + SSE + HTML5 Canvas telemetry dashboard."""

from __future__ import annotations

import json
import math
import re
import threading
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import fields
from typing import Any

from flask import Flask, Response, request

from core.contracts import (
    AgentMatchStanding,
    AuctionResult,
    AuctionType,
    BehaviorProfile,
    Bid,
    Direction,
    GameConfig,
    HumanCommand,
    HumanInputProtocol,
    ItemType,
    MatchSummary,
    Position,
    ReplayFrame,
    ReplayMetadata,
    StaticMazeLayout,
    TelemetrySinkProtocol,
    TelemetryTick,
    TreeVisualPayload,
    to_json_dict,
)

_DEFAULT_MAX_REPLAY_BYTES = 16 * 1024 * 1024  # 16 MiB bound for replay uploads
_MAX_SMALL_JSON_BYTES = 16 * 1024  # 16 KiB bound for control & human commands
_DEFAULT_MAX_PENDING_HUMAN = 64
_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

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
    .human-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 8px 18px;
      border-bottom: 1px solid var(--border);
      background: rgba(21, 31, 50, 0.78);
      font-size: 0.82rem;
    }
    .human-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }
    button, select, input[type="text"], input[type="number"] {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 0.82rem;
    }
    button, select { cursor: pointer; }
    button:hover, select:hover { border-color: var(--cyan); }
    button.active {
      background: rgba(0, 245, 212, 0.16);
      border-color: var(--cyan);
      color: var(--cyan);
    }
    button.accent {
      border-color: var(--gold);
      color: var(--gold);
    }
    .layout-grid {
      display: grid;
      grid-template-columns: minmax(340px, 1.35fr) minmax(340px, 1fr);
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
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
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
    .side-stack, .main-stack {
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
    .tree-svg {
      width: 100%;
      height: 250px;
      background: #060a12;
      border: 1px solid var(--border);
      border-radius: 8px;
      margin-bottom: 8px;
      display: block;
    }
    .replay-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-top: 6px;
    }
    input[type="range"] {
      flex: 1;
      min-width: 140px;
      accent-color: var(--cyan);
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
      <label class="muted" style="display:flex; align-items:center; gap:4px; cursor:pointer;">
        <input id="toggle-heatmap" type="checkbox" checked /> Belief Heatmap
      </label>
    </div>
  </header>

  <section class="human-bar" aria-label="Human Controls">
    <div class="human-group">
      <strong style="color: var(--cyan);">Human Controls</strong>
      <label class="muted">Agent
        <input id="human-agent-id" type="text" value="pacman_0" list="human-agent-list" style="width: 110px;" />
        <datalist id="human-agent-list"><option value="pacman_0"></option></datalist>
      </label>
      <button id="btn-move-n" type="button" data-dir="NORTH">W / &#8593; N</button>
      <button id="btn-move-w" type="button" data-dir="WEST">A / &#8592; W</button>
      <button id="btn-move-stop" type="button" data-dir="STOP">Stop</button>
      <button id="btn-move-e" type="button" data-dir="EAST">D / &#8594; E</button>
      <button id="btn-move-s" type="button" data-dir="SOUTH">S / &#8595; S</button>
    </div>
    <div class="human-group">
      <label class="muted">Bid
        <input id="human-bid-amount" type="number" min="0" step="1" value="20" style="width: 78px;" />
      </label>
      <button id="btn-human-bid" type="button" class="accent">Quick Bid</button>
      <button id="btn-human-dutch" type="button" class="accent">Dutch Claim</button>
      <span id="human-status" class="badge muted">WASD / Arrows active</span>
    </div>
  </section>

  <main class="layout-grid">
    <section class="main-stack">
      <div class="panel">
        <h2>Tactical Maze &amp; Pathing View</h2>
        <div class="canvas-wrap">
          <canvas id="arena-canvas" width="640" height="480"></canvas>
          <div class="legend">
            <span>&#9632; Wall</span>
            <span style="color: var(--gold);">&#9679; Coin / Bribe Path</span>
            <span style="color: var(--cyan);">&#9679; Pacman &amp; A*/Minimax</span>
            <span style="color: var(--magenta);">&#9679; Ghost / Ghost Heat</span>
            <span style="color: #00f5d4;">&#9670; Rival Belief Heat</span>
            <span style="color: #4ea8de;">&#9679; Scared Ghost</span>
          </div>
        </div>
      </div>

      <div class="panel">
        <h2>
          <span>JSONL Match Replay Scrubber</span>
          <span id="replay-status" class="badge muted">LIVE STREAM</span>
        </h2>
        <div class="replay-row">
          <input id="replay-file" type="file" accept=".jsonl,.txt" />
          <button id="btn-replay-live" type="button">Return to Live</button>
        </div>
        <div class="replay-row">
          <button id="btn-replay-prev" type="button">Prev</button>
          <button id="btn-replay-play" type="button">Play</button>
          <button id="btn-replay-next" type="button">Next</button>
          <input id="replay-slider" type="range" min="0" max="0" value="0" />
          <span id="replay-counter" class="muted">0 / 0</span>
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
        <h2>
          <span>ID3 Decision Tree Trace</span>
          <select id="sel-tree-agent"></select>
        </h2>
        <svg id="id3-tree-svg" class="tree-svg" viewBox="0 0 640 260" aria-label="ID3 Tree Visualization"></svg>
        <div id="id3-panel" class="muted">Waiting for agent decision traces...</div>
      </div>
    </section>
  </main>

  <script>
    const state = {
      layout: null,
      tick: null,
      liveTick: null,
      summary: null,
      trees: {},
      controls: { paused: false, speed: 1.0, focus_agent_id: null },
      showHeatmap: true,
      replayMode: false,
      replayMeta: null,
      replayIndex: 0,
      replayPlaying: false,
      replayTimer: null,
      replayRemainingCoins: null,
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

    function parsePosKey(key) {
      const parts = String(key).split(",");
      if (parts.length !== 2) return null;
      const row = Number(parts[0]);
      const col = Number(parts[1]);
      return Number.isFinite(row) && Number.isFinite(col) ? { row, col } : null;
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

    async function sendHumanMove(direction) {
      const agentId = (document.getElementById("human-agent-id").value || "pacman_0").trim() || "pacman_0";
      const turn = state.tick && typeof state.tick.turn === "number" ? state.tick.turn : null;
      const statusEl = document.getElementById("human-status");
      const res = await fetch("/api/human/move", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ direction, agent_id: agentId, turn }),
      });
      if (res.ok) {
        statusEl.textContent = `Move: ${direction} (${agentId})`;
        statusEl.style.color = "var(--cyan)";
      } else {
        const err = await res.json().catch(() => ({ error: "Move rejected" }));
        statusEl.textContent = err.error || "Move rejected";
        statusEl.style.color = "var(--magenta)";
      }
    }

    async function sendHumanBid(acceptDutch = false) {
      const agentId = (document.getElementById("human-agent-id").value || "pacman_0").trim() || "pacman_0";
      const rawAmount = Number(document.getElementById("human-bid-amount").value);
      const ob = state.tick ? state.tick.auction_order_book : null;
      const auctionId = ob && ob.auction_id ? ob.auction_id : null;
      const amount = acceptDutch && ob && typeof ob.current_price === "number" ? ob.current_price : rawAmount;
      const turn = state.tick && typeof state.tick.turn === "number" ? state.tick.turn : null;
      const statusEl = document.getElementById("human-status");
      const res = await fetch("/api/human/bid", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          amount,
          accept_dutch: Boolean(acceptDutch),
          auction_id: auctionId,
          agent_id: agentId,
          turn,
        }),
      });
      if (res.ok) {
        statusEl.textContent = `${acceptDutch ? "Dutch Claim" : "Bid"}: ${Number(amount).toFixed(1)} (${agentId})`;
        statusEl.style.color = "var(--gold)";
      } else {
        const err = await res.json().catch(() => ({ error: "Bid rejected" }));
        statusEl.textContent = err.error || "Bid rejected";
        statusEl.style.color = "var(--magenta)";
      }
    }

    function syncControlUI() {
      const pauseBtn = document.getElementById("btn-pause");
      const resumeBtn = document.getElementById("btn-resume");
      const statusEl = document.getElementById("meta-status");
      pauseBtn.classList.toggle("active", Boolean(state.controls.paused));
      resumeBtn.classList.toggle("active", !state.controls.paused);
      statusEl.textContent = state.replayMode ? "REPLAY" : (state.controls.paused ? "PAUSED" : "RUNNING");

      const speedSel = document.getElementById("sel-speed");
      const speedVal = String(state.controls.speed);
      if ([...speedSel.options].some(o => o.value === speedVal)) {
        speedSel.value = speedVal;
      }

      const focusSel = document.getElementById("sel-focus");
      const agentList = document.getElementById("human-agent-list");
      const treeSel = document.getElementById("sel-tree-agent");
      const prevTreeVal = treeSel.value;

      if (state.tick && Array.isArray(state.tick.agents)) {
        for (const a of state.tick.agents) {
          if (![...focusSel.options].some(o => o.value === a.agent_id)) {
            const opt = document.createElement("option");
            opt.value = a.agent_id;
            opt.textContent = `Fog: ${a.agent_id}`;
            focusSel.appendChild(opt);
          }
          if (![...agentList.options].some(o => o.value === a.agent_id)) {
            const dopt = document.createElement("option");
            dopt.value = a.agent_id;
            agentList.appendChild(dopt);
          }
          if (![...treeSel.options].some(o => o.value === a.agent_id)) {
            const topt = document.createElement("option");
            topt.value = a.agent_id;
            topt.textContent = `${a.agent_id} (${a.profile})`;
            treeSel.appendChild(topt);
          }
        }
      }
      for (const treeKey of Object.keys(state.trees || {})) {
        if (![...treeSel.options].some(o => o.value === `tree:${treeKey}`)) {
          const topt = document.createElement("option");
          topt.value = `tree:${treeKey}`;
          topt.textContent = `Tree: ${treeKey}`;
          treeSel.appendChild(topt);
        }
      }
      if (prevTreeVal && [...treeSel.options].some(o => o.value === prevTreeVal)) {
        treeSel.value = prevTreeVal;
      }
      focusSel.value = state.controls.focus_agent_id || "all";
    }

    function renderHeatmap(ctx, tick, tileSize, focusId) {
      if (!state.showHeatmap || !tick || !Array.isArray(tick.agents)) return;

      const ghostMap = new Map();
      const rivalMap = new Map();
      const agents = focusId
        ? tick.agents.filter(a => a.agent_id === focusId)
        : tick.agents;

      for (const agent of agents) {
        const hm = agent.belief_heatmap;
        if (!hm) continue;
        for (const [k, prob] of Object.entries(hm.ghost_probabilities || {})) {
          const prev = ghostMap.get(k) || 0;
          if (prob > prev) ghostMap.set(k, prob);
        }
        for (const [k, prob] of Object.entries(hm.rival_probabilities || {})) {
          const prev = rivalMap.get(k) || 0;
          if (prob > prev) rivalMap.set(k, prob);
        }
      }

      for (const [k, prob] of ghostMap.entries()) {
        if (prob <= 0.005) continue;
        const pos = parsePosKey(k);
        if (!pos) continue;
        const alpha = Math.min(0.85, 0.14 + Number(prob) * 0.72);
        ctx.fillStyle = `rgba(255, 46, 99, ${alpha.toFixed(3)})`;
        ctx.fillRect(pos.col * tileSize + 1, pos.row * tileSize + 1, tileSize - 2, tileSize - 2);
      }

      for (const [k, prob] of rivalMap.entries()) {
        if (prob <= 0.005) continue;
        const pos = parsePosKey(k);
        if (!pos) continue;
        const alpha = Math.min(0.8, 0.12 + Number(prob) * 0.68);
        ctx.fillStyle = `rgba(0, 245, 212, ${alpha.toFixed(3)})`;
        ctx.fillRect(pos.col * tileSize + 3, pos.row * tileSize + 3, tileSize - 6, tileSize - 6);
        ctx.strokeStyle = "rgba(254, 228, 64, 0.75)";
        ctx.lineWidth = 1;
        ctx.strokeRect(pos.col * tileSize + 3, pos.row * tileSize + 3, tileSize - 6, tileSize - 6);
      }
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

      const coinSource = (state.replayMode && Array.isArray(state.replayRemainingCoins) &&
        (state.replayRemainingCoins.length > 0 || (tick && tick.remaining_coins === 0)))
        ? state.replayRemainingCoins
        : layout.initial_coins;

      if (Array.isArray(coinSource)) {
        for (const coin of coinSource) {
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

      renderHeatmap(ctx, tick, tileSize, focusId);

      // Planned A* / Minimax / MCTS paths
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

    function renderTreeSVG(tick) {
      const svg = document.getElementById("id3-tree-svg");
      while (svg.firstChild) svg.removeChild(svg.firstChild);

      const treeSelVal = document.getElementById("sel-tree-agent").value;
      const agents = (tick && Array.isArray(tick.agents)) ? tick.agents : [];
      let selectedAgent = agents.find(a => a.agent_id === treeSelVal) || agents.find(a => a.id3_trace) || agents[0] || null;
      let tree = null;

      if (treeSelVal && treeSelVal.startsWith("tree:")) {
        tree = state.trees[treeSelVal.slice(5)] || null;
      }
      if (!tree && selectedAgent) {
        tree = state.trees[selectedAgent.agent_id]
          || (selectedAgent.id3_trace && state.trees[selectedAgent.id3_trace.profile])
          || state.trees[selectedAgent.profile]
          || null;
      }
      if (!tree) {
        const values = Object.values(state.trees || {});
        if (values.length > 0) tree = values[0];
      }

      const ns = "http://www.w3.org/2000/svg";
      if (!tree || !Array.isArray(tree.nodes) || tree.nodes.length === 0) {
        const msg = document.createElementNS(ns, "text");
        msg.setAttribute("x", "20");
        msg.setAttribute("y", "36");
        msg.setAttribute("fill", "#8ea0bd");
        msg.setAttribute("font-size", "13");
        msg.setAttribute("font-family", "Consolas, monospace");
        msg.textContent = "No TreeVisualPayload loaded yet (call set_tree_topologies).";
        svg.appendChild(msg);
        return;
      }

      const activeNodes = new Set(tree.active_node_ids || []);
      const activeEdges = new Set(tree.active_edge_keys || []);
      for (const n of tree.nodes) {
        if (n.active) activeNodes.add(n.node_id);
      }
      for (const e of tree.edges || []) {
        if (e.active) activeEdges.add(e.edge_key || `${e.source_id}->${e.target_id}`);
      }

      if (selectedAgent && selectedAgent.id3_trace && Array.isArray(selectedAgent.id3_trace.steps)) {
        const steps = selectedAgent.id3_trace.steps;
        for (let i = 0; i < steps.length; i++) {
          activeNodes.add(steps[i].node_id);
          if (i + 1 < steps.length) {
            activeEdges.add(`${steps[i].node_id}->${steps[i + 1].node_id}`);
          } else {
            const matchEdge = (tree.edges || []).find(
              e => e.source_id === steps[i].node_id && e.branch_label === steps[i].branch_taken
            );
            if (matchEdge) {
              activeEdges.add(matchEdge.edge_key || `${matchEdge.source_id}->${matchEdge.target_id}`);
              activeNodes.add(matchEdge.target_id);
            }
          }
        }
      }

      const W = 640;
      const H = 260;
      const nodesById = new Map();
      const hasCoords = tree.nodes.some(n => Number(n.x) !== 0 || Number(n.y) !== 0);
      const maxDepth = Math.max(1, ...tree.nodes.map(n => Number(n.depth || 0)));

      if (hasCoords) {
        const xs = tree.nodes.map(n => Number(n.x || 0));
        const ys = tree.nodes.map(n => Number(n.y || 0));
        const minX = Math.min(...xs), maxX = Math.max(...xs);
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        const spanX = Math.max(1, maxX - minX);
        const spanY = Math.max(1, maxY - minY);
        for (const n of tree.nodes) {
          const px = spanX > 0 ? 54 + ((Number(n.x) - minX) / spanX) * (W - 108) : W / 2;
          const py = spanY > 0 ? 34 + ((Number(n.y) - minY) / spanY) * (H - 68) : H / 2;
          nodesById.set(n.node_id, { ...n, px, py });
        }
      } else {
        const byDepth = new Map();
        for (const n of tree.nodes) {
          const d = Number(n.depth || 0);
          if (!byDepth.has(d)) byDepth.set(d, []);
          byDepth.get(d).push(n);
        }
        for (const [d, group] of byDepth.entries()) {
          const py = 34 + (d / maxDepth) * (H - 68);
          group.forEach((n, idx) => {
            const px = ((idx + 1) / (group.length + 1)) * W;
            nodesById.set(n.node_id, { ...n, px, py });
          });
        }
      }

      for (const e of tree.edges || []) {
        const src = nodesById.get(e.source_id);
        const dst = nodesById.get(e.target_id);
        if (!src || !dst) continue;
        const key = e.edge_key || `${e.source_id}->${e.target_id}`;
        const isActive = activeEdges.has(key);

        const line = document.createElementNS(ns, "line");
        line.setAttribute("x1", String(src.px));
        line.setAttribute("y1", String(src.py));
        line.setAttribute("x2", String(dst.px));
        line.setAttribute("y2", String(dst.py));
        line.setAttribute("stroke", isActive ? "#00f5d4" : "#2b3e60");
        line.setAttribute("stroke-width", isActive ? "3" : "1.5");
        svg.appendChild(line);

        const lbl = document.createElementNS(ns, "text");
        lbl.setAttribute("x", String((src.px + dst.px) / 2));
        lbl.setAttribute("y", String((src.py + dst.py) / 2 - 4));
        lbl.setAttribute("text-anchor", "middle");
        lbl.setAttribute("fill", isActive ? "#39ff14" : "#8ea0bd");
        lbl.setAttribute("font-size", "9");
        lbl.setAttribute("font-family", "Consolas, monospace");
        lbl.textContent = e.branch_label || "";
        svg.appendChild(lbl);
      }

      for (const n of nodesById.values()) {
        const isActive = activeNodes.has(n.node_id);
        const g = document.createElementNS(ns, "g");
        const rect = document.createElementNS(ns, "rect");
        const boxW = n.is_leaf ? 104 : 96;
        const boxH = 26;
        rect.setAttribute("x", String(n.px - boxW / 2));
        rect.setAttribute("y", String(n.py - boxH / 2));
        rect.setAttribute("width", String(boxW));
        rect.setAttribute("height", String(boxH));
        rect.setAttribute("rx", n.is_leaf ? "12" : "5");
        rect.setAttribute("fill", isActive ? (n.is_leaf ? "rgba(57, 255, 20, 0.22)" : "rgba(0, 245, 212, 0.2)") : "#151f32");
        rect.setAttribute("stroke", isActive ? (n.is_leaf ? "#39ff14" : "#00f5d4") : "#32476b");
        rect.setAttribute("stroke-width", isActive ? "2.2" : "1.2");
        g.appendChild(rect);

        const txt = document.createElementNS(ns, "text");
        txt.setAttribute("x", String(n.px));
        txt.setAttribute("y", String(n.py + 4));
        txt.setAttribute("text-anchor", "middle");
        txt.setAttribute("fill", isActive ? "#ffffff" : "#cbd5e1");
        txt.setAttribute("font-size", "9");
        txt.setAttribute("font-family", "Consolas, monospace");
        const label = n.label || (n.is_leaf ? (n.prediction || n.majority_class) : (n.split_attribute || `#${n.node_id}`));
        txt.textContent = String(label).slice(0, 16);
        g.appendChild(txt);

        const title = document.createElementNS(ns, "title");
        title.textContent = `Node #${n.node_id} | samples=${n.samples} | H=${Number(n.entropy).toFixed(3)} | IG=${Number(n.info_gain).toFixed(3)}`;
        g.appendChild(title);
        svg.appendChild(g);
      }
    }

    function makeEl(tag, text = null, className = null) {
      const el = document.createElement(tag);
      if (className) el.className = className;
      if (text !== null && text !== undefined) el.textContent = String(text);
      return el;
    }

    function renderPanels() {
      const tick = state.tick;
      renderTreeSVG(tick);
      if (!tick) return;

      document.getElementById("meta-match").textContent = tick.match_id || "-";
      document.getElementById("meta-turn").textContent = String(tick.turn ?? 0);
      document.getElementById("meta-supply").textContent = Number(tick.total_money_supply ?? 0).toFixed(2);
      document.getElementById("meta-coins").textContent = String(tick.remaining_coins ?? 0);

      const tbody = document.getElementById("agents-tbody");
      const rows = [];
      for (const a of tick.agents || []) {
        const tr = document.createElement("tr");

        const tdAgent = document.createElement("td");
        tdAgent.appendChild(makeEl("strong", a.agent_id));
        if (!a.alive) tdAgent.appendChild(document.createTextNode(" (DEAD)"));
        tr.appendChild(tdAgent);

        const tdProf = document.createElement("td");
        const profBadge = makeEl("span", a.profile, "badge");
        profBadge.style.color = PROFILE_COLORS[a.profile] || "#fff";
        tdProf.appendChild(profBadge);
        tr.appendChild(tdProf);

        tr.appendChild(makeEl("td", Number(a.wallet).toFixed(1)));
        tr.appendChild(makeEl("td", String(a.lives)));
        tr.appendChild(makeEl("td", Number(a.score).toFixed(1)));
        tr.appendChild(makeEl("td", a.decision_class));
        rows.push(tr);
      }
      tbody.replaceChildren(...rows);

      const obEl = document.getElementById("order-book");
      const ob = tick.auction_order_book;
      if (!ob) {
        obEl.replaceChildren(makeEl("span", "No active auction on this tick.", "muted"));
      } else {
        const obNodes = [];
        const hdr = document.createElement("div");
        hdr.appendChild(makeEl("strong", ob.auction_type));
        hdr.appendChild(document.createTextNode(` // ${String(ob.item_type || "")} `));
        hdr.appendChild(makeEl("span", ob.status, "badge"));
        obNodes.push(hdr);

        obNodes.push(
          makeEl(
            "div",
            `Reserve: ${Number(ob.reserve_price).toFixed(2)} | Current: ${Number(ob.current_price).toFixed(2)}`,
            "muted"
          )
        );

        if (ob.result) {
          const resDiv = document.createElement("div");
          resDiv.appendChild(document.createTextNode("Winner: "));
          resDiv.appendChild(makeEl("strong", ob.result.winner_id || "NONE"));
          resDiv.appendChild(document.createTextNode(" @ "));
          resDiv.appendChild(makeEl("strong", Number(ob.result.clearing_price).toFixed(2)));
          obNodes.push(resDiv);
        }

        const ul = document.createElement("ul");
        ul.style.margin = "6px 0 0 18px";
        ul.style.padding = "0";
        const bids = Array.isArray(ob.bids) ? ob.bids : [];
        if (bids.length === 0) {
          ul.appendChild(makeEl("li", "No bids submitted", "muted"));
        } else {
          for (const b of bids) {
            const li = document.createElement("li");
            li.appendChild(document.createTextNode(`${String(b.agent_id || "")}: `));
            li.appendChild(makeEl("strong", Number(b.amount).toFixed(2)));
            if (b.accept_dutch) li.appendChild(document.createTextNode(" (ACCEPT)"));
            ul.appendChild(li);
          }
        }
        obNodes.push(ul);
        obEl.replaceChildren(...obNodes);
      }

      const id3El = document.getElementById("id3-panel");
      const traces = (tick.agents || []).filter(a => a.id3_trace);
      if (traces.length === 0) {
        id3El.replaceChildren(makeEl("span", "No ID3DecisionTrace emitted on this tick.", "muted"));
      } else {
        const cards = traces.map(a => {
          const t = a.id3_trace;
          const card = makeEl("div", null, "trace-card");
          const hdr = makeEl("div", null, "trace-header");
          hdr.appendChild(makeEl("span", `${String(a.agent_id || "")} (${String(t.profile || "")} gen ${String(t.generation ?? 0)})`));
          const predSpan = makeEl("span", `${String(t.predicted_class || "")} (${(Number(t.confidence) * 100).toFixed(0)}%)`);
          predSpan.style.color = "var(--cyan)";
          hdr.appendChild(predSpan);
          card.appendChild(hdr);

          const steps = Array.isArray(t.steps) ? t.steps : [];
          if (steps.length === 0) {
            card.appendChild(makeEl("div", "Direct leaf prediction", "muted"));
          } else {
            for (const s of steps) {
              const stepDiv = makeEl("div", null, "trace-step");
              stepDiv.appendChild(
                document.createTextNode(
                  `#${String(s.node_id)} ${String(s.attribute)} ${String(s.operator)} ${String(s.split_value)} (obs=${String(s.observed_value)}) -> `
                )
              );
              stepDiv.appendChild(makeEl("strong", s.branch_taken));
              stepDiv.appendChild(
                document.createTextNode(
                  ` [H=${Number(s.entropy).toFixed(3)}, IG=${Number(s.info_gain).toFixed(3)}, n=${String(s.samples)}]`
                )
              );
              card.appendChild(stepDiv);
            }
          }
          return card;
        });
        id3El.replaceChildren(...cards);
      }
    }

    function syncReplayUI() {
      const total = state.replayMeta ? Number(state.replayMeta.total_frames || 0) : 0;
      const slider = document.getElementById("replay-slider");
      slider.max = String(Math.max(0, total - 1));
      slider.value = String(Math.min(state.replayIndex, Math.max(0, total - 1)));
      document.getElementById("replay-counter").textContent = total > 0 ? `${state.replayIndex + 1} / ${total}` : "0 / 0";
      document.getElementById("replay-status").textContent = state.replayMode ? `REPLAY (${state.replayMeta?.match_id || "-"})` : "LIVE STREAM";
      document.getElementById("btn-replay-play").textContent = state.replayPlaying ? "Pause" : "Play";
    }

    async function loadReplayFrame(index) {
      const total = state.replayMeta ? Number(state.replayMeta.total_frames || 0) : 0;
      if (total <= 0) return;
      const clamped = Math.max(0, Math.min(total - 1, Number(index)));
      const res = await fetch(`/api/replay/frame/${clamped}`);
      if (!res.ok) return;
      const frame = await res.json();
      state.replayMode = true;
      state.replayIndex = clamped;
      state.tick = frame.tick;
      state.replayRemainingCoins = Array.isArray(frame.remaining_coin_positions) ? frame.remaining_coin_positions : null;
      if (frame.layout) {
        state.layout = frame.layout;
      } else if (state.replayMeta && state.replayMeta.layout) {
        state.layout = state.replayMeta.layout;
      }
      syncReplayUI();
      renderAll();
    }

    function stopReplayPlayback() {
      if (state.replayTimer) {
        clearInterval(state.replayTimer);
        state.replayTimer = null;
      }
      state.replayPlaying = false;
      syncReplayUI();
    }

    function renderAll() {
      syncControlUI();
      syncReplayUI();
      renderMaze();
      renderPanels();
    }

    async function loadInitialState() {
      const res = await fetch("/api/state");
      if (!res.ok) return;
      const data = await res.json();
      state.layout = data.layout;
      state.tick = data.tick;
      state.liveTick = data.tick;
      state.summary = data.summary;
      if (data.trees) state.trees = data.trees;
      if (data.controls) state.controls = data.controls;
      if (!state.tick) {
        const metaRes = await fetch("/api/replay/meta").catch(() => null);
        if (metaRes && metaRes.ok) {
          const replayData = await metaRes.json();
          if (replayData.loaded && replayData.meta && Number(replayData.meta.total_frames || 0) > 0) {
            state.replayMeta = replayData.meta;
            await loadReplayFrame(0);
            return;
          }
        }
      }
      renderAll();
    }

    function connectStream() {
      const evtSource = new EventSource("/api/stream");
      evtSource.onmessage = (event) => {
        if (!event.data || event.data === "null") return;
        const tick = JSON.parse(event.data);
        state.liveTick = tick;
        if (state.replayMode) return;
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
    document.getElementById("sel-tree-agent").addEventListener("change", () => renderPanels());
    document.getElementById("toggle-heatmap").addEventListener("change", (e) => {
      state.showHeatmap = Boolean(e.target.checked);
      renderMaze();
    });

    for (const btn of document.querySelectorAll("[data-dir]")) {
      btn.addEventListener("click", () => sendHumanMove(btn.getAttribute("data-dir")));
    }
    document.getElementById("btn-human-bid").addEventListener("click", () => sendHumanBid(false));
    document.getElementById("btn-human-dutch").addEventListener("click", () => sendHumanBid(true));

    window.addEventListener("keydown", (e) => {
      const tag = document.activeElement ? document.activeElement.tagName : "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const keyMap = {
        ArrowUp: "NORTH", w: "NORTH", W: "NORTH",
        ArrowDown: "SOUTH", s: "SOUTH", S: "SOUTH",
        ArrowLeft: "WEST", a: "WEST", A: "WEST",
        ArrowRight: "EAST", d: "EAST", D: "EAST",
        " ": "STOP", x: "STOP", X: "STOP",
      };
      const dir = keyMap[e.key];
      if (!dir) return;
      if (e.key.startsWith("Arrow") || e.key === " ") e.preventDefault();
      sendHumanMove(dir);
    });

    document.getElementById("replay-file").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async () => {
        const res = await fetch("/api/replay/load", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ jsonl: String(reader.result || "") }),
        });
        if (res.ok) {
          const data = await res.json();
          state.replayMeta = data.meta;
          stopReplayPlayback();
          await loadReplayFrame(0);
        } else {
          const err = await res.json().catch(() => ({ error: "Invalid JSONL" }));
          document.getElementById("replay-status").textContent = err.error || "LOAD ERROR";
        }
      };
      reader.readAsText(file);
    });

    document.getElementById("replay-slider").addEventListener("input", (e) => {
      stopReplayPlayback();
      loadReplayFrame(Number(e.target.value));
    });
    document.getElementById("btn-replay-prev").addEventListener("click", () => {
      stopReplayPlayback();
      loadReplayFrame(state.replayIndex - 1);
    });
    document.getElementById("btn-replay-next").addEventListener("click", () => {
      stopReplayPlayback();
      loadReplayFrame(state.replayIndex + 1);
    });
    document.getElementById("btn-replay-play").addEventListener("click", () => {
      if (!state.replayMeta || !state.replayMeta.total_frames) return;
      if (state.replayPlaying) {
        stopReplayPlayback();
        return;
      }
      state.replayPlaying = true;
      syncReplayUI();
      state.replayTimer = setInterval(() => {
        const total = state.replayMeta.total_frames;
        if (state.replayIndex + 1 >= total) {
          stopReplayPlayback();
          return;
        }
        loadReplayFrame(state.replayIndex + 1);
      }, 250);
    });
    document.getElementById("btn-replay-live").addEventListener("click", () => {
      stopReplayPlayback();
      state.replayMode = false;
      state.replayRemainingCoins = null;
      if (state.liveTick) state.tick = state.liveTick;
      loadInitialState();
    });

    loadInitialState().then(connectStream);
  </script>
</body>
</html>
"""


def _validate_agent_id(agent_id: Any) -> str:
    if not isinstance(agent_id, str):
        raise TypeError(f"agent_id must be a string, got {type(agent_id).__name__}")
    cleaned = agent_id.strip()
    if not cleaned:
        raise ValueError("agent_id must be a non-empty string")
    if not _AGENT_ID_RE.fullmatch(cleaned):
        raise ValueError(
            "agent_id must be 1..64 characters matching [A-Za-z0-9_.-]"
        )
    return cleaned


def _validate_auction_id(auction_id: Any) -> str | None:
    if auction_id is None:
        return None
    if not isinstance(auction_id, str):
        raise TypeError(f"auction_id must be a str or None, got {type(auction_id).__name__}")
    cleaned = auction_id.strip()
    if not cleaned:
        return None
    if len(cleaned) > 128:
        raise ValueError("auction_id exceeds maximum length (128)")
    return cleaned


def _validate_direction(direction: Any) -> Direction:
    if isinstance(direction, Direction):
        return direction
    if isinstance(direction, str):
        cleaned = direction.strip().upper()
        try:
            return Direction(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid direction: {direction!r}") from exc
    raise TypeError(f"direction must be a Direction or str, got {type(direction).__name__}")


def _validate_turn(turn: Any) -> int | None:
    if turn is None:
        return None
    if isinstance(turn, bool) or not isinstance(turn, int):
        raise TypeError(f"turn must be an integer or None, got {type(turn).__name__}")
    if turn < 0:
        raise ValueError(f"turn must be non-negative, got {turn!r}")
    return turn


def _validate_finite_non_negative(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if fval < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return fval


def _reject_non_finite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def _parse_finite_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float literal is not allowed: {raw!r}")
    return val


def _parse_position(raw: Any) -> Position:
    if not isinstance(raw, Mapping):
        raise ValueError("Position must be an object")
    row = raw.get("row")
    col = raw.get("col")
    if isinstance(row, bool) or not isinstance(row, int):
        raise ValueError("Position.row must be an int")
    if isinstance(col, bool) or not isinstance(col, int):
        raise ValueError("Position.col must be an int")
    return Position(row=row, col=col)


def _parse_layout(raw: Any) -> StaticMazeLayout | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("layout must be an object")
    raw_walls = raw.get("walls")
    if not isinstance(raw_walls, Sequence) or isinstance(raw_walls, (str, bytes)):
        raise ValueError("layout.walls must be a 2D array")
    walls = tuple(tuple(bool(cell) for cell in row) for row in raw_walls)
    height = raw.get("height", len(walls))
    width = raw.get("width", len(walls[0]) if walls else 0)
    if isinstance(height, bool) or not isinstance(height, int) or height < 0 or height > 512:
        raise ValueError("layout.height must be an int in 0..512")
    if isinstance(width, bool) or not isinstance(width, int) or width < 0 or width > 512:
        raise ValueError("layout.width must be an int in 0..512")
    if len(walls) != height or any(len(row) != width for row in walls):
        raise ValueError("layout.walls dimensions must match layout.height and layout.width")
    spawn_points = tuple(_parse_position(p) for p in raw.get("spawn_points", ()))
    ghost_spawns = tuple(_parse_position(p) for p in raw.get("ghost_spawns", ()))
    initial_coins = frozenset(_parse_position(p) for p in raw.get("initial_coins", ()))
    layout_name = str(raw.get("layout_name", "cyber_arena"))
    total_walkable = raw.get("total_walkable_tiles", 0)
    if isinstance(total_walkable, bool) or not isinstance(total_walkable, int) or total_walkable < 0:
        total_walkable = 0
    return StaticMazeLayout(
        width=width,
        height=height,
        walls=walls,
        spawn_points=spawn_points,
        ghost_spawns=ghost_spawns,
        layout_name=layout_name,
        initial_coins=initial_coins,
        total_walkable_tiles=total_walkable,
    )


def _parse_game_config(raw: Any) -> GameConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("config must be an object")
    valid_fields = {f.name for f in fields(GameConfig)}
    kwargs = {k: v for k, v in raw.items() if k in valid_fields}
    return GameConfig(**kwargs)


def _coerce_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _coerce_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return value


def _parse_match_summary(raw: Any) -> MatchSummary | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("summary must be an object")
    standings_raw = raw.get("standings", ())
    if not isinstance(standings_raw, Sequence) or isinstance(standings_raw, (str, bytes)):
        raise ValueError("summary.standings must be a list")
    standings: list[AgentMatchStanding] = []
    for item in standings_raw:
        if not isinstance(item, Mapping):
            continue
        standings.append(
            AgentMatchStanding(
                rank=_coerce_int("standing.rank", item["rank"]),
                agent_id=str(item["agent_id"]),
                profile=BehaviorProfile(str(item["profile"])),
                final_wallet=_coerce_finite_float("standing.final_wallet", item["final_wallet"]),
                turns_survived=_coerce_int("standing.turns_survived", item["turns_survived"]),
                remaining_lives=_coerce_int("standing.remaining_lives", item["remaining_lives"]),
                final_score=_coerce_finite_float("standing.final_score", item["final_score"]),
                coins_collected=_coerce_int("standing.coins_collected", item.get("coins_collected", 0)),
                ghosts_eaten=_coerce_int("standing.ghosts_eaten", item.get("ghosts_eaten", 0)),
                auctions_won=_coerce_int("standing.auctions_won", item.get("auctions_won", 0)),
                total_spent=_coerce_finite_float("standing.total_spent", item.get("total_spent", 0.0)),
            )
        )
    history_raw = raw.get("auction_history", ())
    if not isinstance(history_raw, Sequence) or isinstance(history_raw, (str, bytes)):
        raise ValueError("summary.auction_history must be a list")
    history: list[AuctionResult] = []
    for item in history_raw:
        if not isinstance(item, Mapping):
            continue
        bids = tuple(
            Bid(
                agent_id=str(b["agent_id"]),
                auction_id=str(b["auction_id"]),
                amount=_coerce_finite_float("bid.amount", b["amount"]),
                accept_dutch=bool(b.get("accept_dutch", False)),
            )
            for b in item.get("bids", ())
            if isinstance(b, Mapping)
        )
        history.append(
            AuctionResult(
                auction_id=str(item["auction_id"]),
                auction_type=AuctionType(str(item["auction_type"])),
                item_type=ItemType(str(item["item_type"])),
                winner_id=str(item["winner_id"]) if item.get("winner_id") is not None else None,
                clearing_price=_coerce_finite_float("auction.clearing_price", item["clearing_price"]),
                winning_bid=_coerce_finite_float("auction.winning_bid", item["winning_bid"]),
                second_price=(
                    _coerce_finite_float("auction.second_price", item["second_price"])
                    if item.get("second_price") is not None
                    else None
                ),
                all_bids_count=_coerce_int("auction.all_bids_count", item["all_bids_count"]),
                resolved_turn=_coerce_int("auction.resolved_turn", item["resolved_turn"]),
                bids=bids,
            )
        )
    return MatchSummary(
        match_id=str(raw["match_id"]),
        generation=_coerce_int("summary.generation", raw.get("generation", 0)),
        seed=_coerce_int("summary.seed", raw.get("seed", 0)),
        layout_name=str(raw.get("layout_name", "cyber_arena")),
        total_turns=_coerce_int("summary.total_turns", raw.get("total_turns", 0)),
        winner_id=str(raw.get("winner_id", "")),
        top_quartile_agent_ids=tuple(str(x) for x in raw.get("top_quartile_agent_ids", ())),
        standings=tuple(standings),
        auction_history=tuple(history),
        duration_ms=_coerce_finite_float("summary.duration_ms", raw.get("duration_ms", 0.0)),
    )


def _is_valid_tick_dict(obj: Mapping[str, Any]) -> bool:
    turn = obj.get("turn")
    if isinstance(turn, bool) or not isinstance(turn, int) or turn < 0:
        return False
    agents = obj.get("agents")
    ghosts = obj.get("ghosts")
    if not isinstance(agents, list) or not isinstance(ghosts, list):
        return False
    return all(isinstance(a, dict) for a in agents) and all(isinstance(g, dict) for g in ghosts)


def _normalize_replay_frame(obj: Mapping[str, Any], index: int) -> dict[str, Any] | None:
    if isinstance(obj.get("tick"), Mapping) and _is_valid_tick_dict(obj["tick"]):
        turn = obj.get("turn")
        if isinstance(turn, bool) or not isinstance(turn, int) or turn < 0:
            turn = int(obj["tick"]["turn"])
        frame = dict(obj)
        frame["match_id"] = str(obj.get("match_id") or obj["tick"].get("match_id") or "")
        frame["turn"] = turn
        frame.setdefault("frame_index", index)
        frame.setdefault("remaining_coin_positions", [])
        frame.setdefault("ghost_pressure_tier", 0)
        frame.setdefault("liquidity_tax_collected", 0.0)
        frame.setdefault("timestamp_ms", 0.0)
        frame.setdefault("is_terminal", False)
        frame.setdefault("layout", None)
        frame.setdefault("schema_version", "2.0")
        return frame

    if "tick" not in obj and _is_valid_tick_dict(obj):
        tick_dict = dict(obj)
        return {
            "match_id": str(tick_dict.get("match_id", "")),
            "turn": int(tick_dict["turn"]),
            "tick": tick_dict,
            "frame_index": index,
            "remaining_coin_positions": [],
            "ghost_pressure_tier": 0,
            "liquidity_tax_collected": 0.0,
            "timestamp_ms": 0.0,
            "is_terminal": False,
            "layout": None,
            "schema_version": "2.0",
        }
    return None


class DashboardServer:
    """Thread-safe Flask + SSE real-time telemetry sink and human input bridge.

    Implements both ``TelemetrySinkProtocol`` and ``HumanInputProtocol``.
    """

    updates_trees_on_tick: bool = True

    def __init__(
        self,
        max_stream_buffer: int = 256,
        max_replay_bytes: int = _DEFAULT_MAX_REPLAY_BYTES,
        max_pending_agents: int = _DEFAULT_MAX_PENDING_HUMAN,
        allowed_human_agent_ids: Sequence[str] | None = None,
    ) -> None:
        if isinstance(max_stream_buffer, bool) or not isinstance(max_stream_buffer, int):
            raise TypeError("max_stream_buffer must be an integer")
        if max_stream_buffer < 1:
            raise ValueError(f"max_stream_buffer must be >= 1, got {max_stream_buffer}")
        if isinstance(max_replay_bytes, bool) or not isinstance(max_replay_bytes, int):
            raise TypeError("max_replay_bytes must be an integer")
        if max_replay_bytes < 1024:
            raise ValueError(f"max_replay_bytes must be >= 1024, got {max_replay_bytes}")
        if isinstance(max_pending_agents, bool) or not isinstance(max_pending_agents, int):
            raise TypeError("max_pending_agents must be an integer")
        if max_pending_agents < 1:
            raise ValueError(f"max_pending_agents must be >= 1, got {max_pending_agents}")

        self._max_replay_bytes = max_replay_bytes
        self._max_pending_agents = max_pending_agents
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

        # HumanInputProtocol pending per-agent command buffers & optional allowlist
        self._human_seq: int = 0
        self._pending_human: dict[str, dict[str, Any]] = {}
        self._allowed_human_agent_ids: frozenset[str] | None = (
            frozenset(_validate_agent_id(aid) for aid in allowed_human_agent_ids)
            if allowed_human_agent_ids is not None
            else None
        )

        # Serialized ID3 tree topologies keyed by agent_id or profile name + edge lookup for O(steps) highlights
        self._tree_topologies: dict[str, dict[str, Any]] = {}
        self._tree_edge_lookup: dict[str, dict[tuple[int, str], tuple[int, str]]] = {}

        # Replay scrubber state
        self._replay_frames: list[dict[str, Any]] = []
        self._replay_meta: ReplayMetadata | None = None
        self._replay_meta_dict: dict[str, Any] | None = None

    def set_allowed_human_agents(self, agent_ids: Sequence[str] | None) -> None:
        """Restrict human input commands to ``agent_ids``, or ``None`` to allow any valid ID."""
        validated = (
            frozenset(_validate_agent_id(aid) for aid in agent_ids)
            if agent_ids is not None
            else None
        )
        with self._lock:
            self._allowed_human_agent_ids = validated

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

    # ------------------------------------------------------------------
    # TelemetrySinkProtocol
    # ------------------------------------------------------------------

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
            self._stream_frames.clear()
            self._condition.notify_all()

    def _update_tree_highlights_locked(self, tick: TelemetryTick) -> None:
        if not self._tree_topologies:
            return
        for snap in tick.agents:
            trace = snap.id3_trace
            if trace is None:
                continue
            aid = snap.agent_id
            tree_dict = self._tree_topologies.get(aid)
            if tree_dict is None:
                continue
            lookup = self._tree_edge_lookup.get(aid, {})
            root_id = tree_dict.get("root_id", 0)
            active_nodes: list[int] = []
            active_node_set: set[int] = set()
            active_edges: list[str] = []
            active_edge_set: set[str] = set()
            terminal_id: int | None = root_id

            for step in trace.steps:
                nid = step.node_id
                if nid not in active_node_set:
                    active_node_set.add(nid)
                    active_nodes.append(nid)
                if step.branch_taken == "FALLBACK":
                    terminal_id = nid
                    break
                nxt = lookup.get((nid, step.branch_taken))
                if nxt is None:
                    terminal_id = None
                    break
                target_id, edge_key = nxt
                if edge_key not in active_edge_set:
                    active_edge_set.add(edge_key)
                    active_edges.append(edge_key)
                terminal_id = target_id
            if terminal_id is not None and terminal_id not in active_node_set:
                active_node_set.add(terminal_id)
                active_nodes.append(terminal_id)

            updated_nodes = [
                {**n, "active": n["node_id"] in active_node_set}
                for n in tree_dict.get("nodes", ())
            ]
            updated_edges = [
                {**e, "active": (e.get("edge_key") or f"{e['source_id']}->{e['target_id']}") in active_edge_set}
                for e in tree_dict.get("edges", ())
            ]
            self._tree_topologies[aid] = {
                **tree_dict,
                "nodes": updated_nodes,
                "edges": updated_edges,
                "active_node_ids": active_nodes,
                "active_edge_keys": active_edges,
                "predicted_class": trace.predicted_class.value,
                "confidence": trace.confidence,
                "turn": tick.turn,
            }

    def on_tick(self, tick: TelemetryTick) -> None:
        serialized = to_json_dict(tick)
        with self._condition:
            self._latest_tick = tick
            self._seq += 1
            self._stream_frames.append((self._seq, serialized))
            self._update_tree_highlights_locked(tick)
            self._condition.notify_all()

    def on_match_end(self, summary: MatchSummary) -> None:
        with self._condition:
            self._summary = summary
            self._condition.notify_all()

    # ------------------------------------------------------------------
    # HumanInputProtocol
    # ------------------------------------------------------------------

    def _check_human_agent_slot(self, agent_id: str) -> None:
        if (
            self._allowed_human_agent_ids is not None
            and agent_id not in self._allowed_human_agent_ids
        ):
            raise ValueError(f"Unauthorized human agent_id: {agent_id!r}")
        if (
            agent_id not in self._pending_human
            and len(self._pending_human) >= self._max_pending_agents
        ):
            raise ValueError(
                f"Pending human command buffer is full (max {self._max_pending_agents} agents)"
            )

    def submit_move(
        self,
        direction: Direction,
        agent_id: str = "pacman_0",
        turn: int | None = None,
    ) -> HumanCommand:
        """Thread-safely queue a directional move for ``agent_id``."""
        validated_dir = _validate_direction(direction)
        validated_agent = _validate_agent_id(agent_id)
        validated_turn = _validate_turn(turn)

        with self._lock:
            self._check_human_agent_slot(validated_agent)
            self._human_seq += 1
            seq = self._human_seq
            slot = self._pending_human.setdefault(validated_agent, {})
            slot["move"] = validated_dir
            slot["move_seq"] = seq
            if validated_turn is not None:
                slot["turn"] = validated_turn
            elif "turn" not in slot:
                slot["turn"] = None

        return HumanCommand(
            agent_id=validated_agent,
            move=validated_dir,
            issued_at_turn=validated_turn,
            seq=seq,
        )

    def submit_bid(
        self,
        amount: float,
        accept_dutch: bool = False,
        auction_id: str | None = None,
        agent_id: str = "pacman_0",
        turn: int | None = None,
    ) -> HumanCommand:
        """Thread-safely queue an auction bid / Dutch acceptance for ``agent_id``."""
        validated_amount = _validate_finite_non_negative("amount", amount)
        if not isinstance(accept_dutch, bool):
            raise TypeError(f"accept_dutch must be a bool, got {type(accept_dutch).__name__}")
        validated_auction = _validate_auction_id(auction_id)
        validated_agent = _validate_agent_id(agent_id)
        validated_turn = _validate_turn(turn)

        with self._lock:
            self._check_human_agent_slot(validated_agent)
            self._human_seq += 1
            seq = self._human_seq
            slot = self._pending_human.setdefault(validated_agent, {})
            slot["bid_amount"] = validated_amount
            slot["accept_dutch"] = accept_dutch
            slot["auction_id"] = validated_auction
            slot["bid_seq"] = seq
            if validated_turn is not None:
                slot["turn"] = validated_turn
            elif "turn" not in slot:
                slot["turn"] = None

        return HumanCommand(
            agent_id=validated_agent,
            bid_amount=validated_amount,
            accept_dutch=accept_dutch,
            auction_id=validated_auction,
            issued_at_turn=validated_turn,
            seq=seq,
        )

    def poll_command(self, agent_id: str = "pacman_0") -> HumanCommand | None:
        """Atomically pop and coalesce pending move + bid for ``agent_id`` without blocking."""
        validated_agent = _validate_agent_id(agent_id)
        with self._lock:
            slot = self._pending_human.pop(validated_agent, None)
            if not slot:
                return None
            seq = max(int(slot.get("move_seq", 0)), int(slot.get("bid_seq", 0)))
            return HumanCommand(
                agent_id=validated_agent,
                move=slot.get("move"),
                bid_amount=slot.get("bid_amount"),
                accept_dutch=bool(slot.get("accept_dutch", False)),
                auction_id=slot.get("auction_id"),
                issued_at_turn=slot.get("turn"),
                seq=seq,
            )

    # ------------------------------------------------------------------
    # Live ID3 Tree Topology Store
    # ------------------------------------------------------------------

    def set_tree_topologies(
        self,
        topologies: Mapping[str, TreeVisualPayload] | Mapping[BehaviorProfile, TreeVisualPayload],
    ) -> None:
        """Thread-safely store serialized ``TreeVisualPayload`` objects for UI visualization."""
        if not isinstance(topologies, Mapping):
            raise TypeError("topologies must be a mapping")
        serialized: dict[str, dict[str, Any]] = {}
        lookups: dict[str, dict[tuple[int, str], tuple[int, str]]] = {}
        for key, payload in topologies.items():
            if not isinstance(payload, TreeVisualPayload):
                raise TypeError(
                    f"topologies values must be TreeVisualPayload, got {type(payload).__name__}"
                )
            norm_key = key.value if isinstance(key, BehaviorProfile) else _validate_agent_id(str(key))
            tree_dict = to_json_dict(payload)
            serialized[norm_key] = tree_dict
            lookups[norm_key] = {
                (int(e["source_id"]), str(e["branch_label"])): (
                    int(e["target_id"]),
                    str(e.get("edge_key") or f"{e['source_id']}->{e['target_id']}"),
                )
                for e in tree_dict.get("edges", ())
            }

        with self._condition:
            self._tree_topologies = serialized
            self._tree_edge_lookup = lookups
            self._condition.notify_all()

    def get_tree_topologies(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return dict(self._tree_topologies)

    # ------------------------------------------------------------------
    # JSONL Match Replay Loader
    # ------------------------------------------------------------------

    def load_replay_jsonl(self, lines_or_text: str | Sequence[str]) -> ReplayMetadata:
        """Safely parse JSONL replay lines without opening files or executing code.

        Supports ``ReplayFrame``, ``TelemetryTick``, ``ReplayMetadata`` headers, and
        ``MatchSummary`` lines. Empty or malformed lines are skipped cleanly, and
        ``ValueError`` is raised when zero valid frames are extracted.
        """
        if isinstance(lines_or_text, str):
            raw_lines = lines_or_text.splitlines()
        elif isinstance(lines_or_text, Sequence) and not isinstance(lines_or_text, (bytes, bytearray)):
            raw_lines = []
            for idx, item in enumerate(lines_or_text):
                if not isinstance(item, str):
                    raise TypeError(f"Replay line {idx} must be a str, got {type(item).__name__}")
                raw_lines.append(item)
        else:
            raise TypeError("lines_or_text must be a str or Sequence[str]")

        frames: list[dict[str, Any]] = []
        header_meta: dict[str, Any] | None = None
        summary_dict: dict[str, Any] | None = None
        inferred_layout_dict: dict[str, Any] | None = None
        inferred_match_id: str | None = None

        for raw_line in raw_lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(
                    stripped,
                    parse_constant=_reject_non_finite_json,
                    parse_float=_parse_finite_float,
                )
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(parsed, dict):
                continue

            frame = _normalize_replay_frame(parsed, len(frames))
            if frame is not None:
                frames.append(frame)
                if not inferred_match_id and frame.get("match_id"):
                    inferred_match_id = str(frame["match_id"])
                if inferred_layout_dict is None and isinstance(frame.get("layout"), dict):
                    inferred_layout_dict = frame["layout"]
                continue

            if isinstance(parsed.get("standings"), list) and isinstance(parsed.get("winner_id"), str):
                summary_dict = parsed
                if not inferred_match_id and parsed.get("match_id"):
                    inferred_match_id = str(parsed["match_id"])
                continue

            if isinstance(parsed.get("match_id"), str) and (
                "total_frames" in parsed
                or "layout" in parsed
                or "config" in parsed
                or "summary" in parsed
            ):
                header_meta = parsed
                if not inferred_match_id and parsed.get("match_id"):
                    inferred_match_id = str(parsed["match_id"])

        if not frames:
            raise ValueError("Replay JSONL is empty or contains zero valid frames")

        match_id = (
            str(header_meta["match_id"])
            if header_meta and header_meta.get("match_id")
            else (inferred_match_id or "replay")
        )

        layout_obj: StaticMazeLayout | None = None
        for candidate in (header_meta.get("layout") if header_meta else None, inferred_layout_dict):
            if candidate is not None:
                try:
                    layout_obj = _parse_layout(candidate)
                    if layout_obj is not None:
                        break
                except (TypeError, ValueError):
                    layout_obj = None

        config_obj: GameConfig | None = None
        if header_meta and header_meta.get("config") is not None:
            try:
                config_obj = _parse_game_config(header_meta.get("config"))
            except (TypeError, ValueError):
                config_obj = None

        summary_obj: MatchSummary | None = None
        for candidate in (header_meta.get("summary") if header_meta else None, summary_dict):
            if candidate is not None:
                try:
                    summary_obj = _parse_match_summary(candidate)
                    if summary_obj is not None:
                        break
                except (TypeError, ValueError, KeyError):
                    summary_obj = None

        schema_version = (
            str(header_meta.get("schema_version", "2.0"))
            if header_meta
            else str(frames[0].get("schema_version", "2.0"))
        )
        meta = ReplayMetadata(
            match_id=match_id,
            layout=layout_obj,
            config=config_obj,
            summary=summary_obj,
            total_frames=len(frames),
            schema_version=schema_version,
        )
        meta_dict = to_json_dict(meta)

        with self._lock:
            self._replay_frames = frames
            self._replay_meta = meta
            self._replay_meta_dict = meta_dict

        return meta

    def get_replay_meta(self) -> dict[str, Any]:
        with self._lock:
            if self._replay_meta_dict is None:
                return {"loaded": False, "meta": None}
            return {"loaded": True, "meta": dict(self._replay_meta_dict)}

    # ------------------------------------------------------------------
    # State & Control Helpers
    # ------------------------------------------------------------------

    def _build_state_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "match_id": self._match_id,
                "layout": to_json_dict(self._layout) if self._layout is not None else None,
                "config": to_json_dict(self._config) if self._config is not None else None,
                "tick": to_json_dict(self._latest_tick) if self._latest_tick is not None else None,
                "summary": to_json_dict(self._summary) if self._summary is not None else None,
                "trees": dict(self._tree_topologies),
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
                    if cleaned.lower() in ("", "all"):
                        self._controls["focus_agent_id"] = None
                        return True, ""
                    try:
                        validated_focus = _validate_agent_id(cleaned)
                    except ValueError as exc:
                        return False, str(exc)
                    self._controls["focus_agent_id"] = validated_focus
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
            yield f"data: {json.dumps(frame, allow_nan=False)}\n\n"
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
                yield f"data: {json.dumps(frame, allow_nan=False)}\n\n"
                emitted += 1
                if max_events is not None and emitted >= max_events:
                    return

    def _json_error(self, message: str, status: int = 400) -> Response:
        return Response(
            json.dumps({"error": message}, allow_nan=False),
            status=status,
            mimetype="application/json",
        )

    def _read_bounded_json_object(
        self, max_body_bytes: int
    ) -> tuple[dict[str, Any] | None, Response | None]:
        if request.content_length is not None and request.content_length > max_body_bytes:
            return None, self._json_error("Payload exceeds maximum allowed size", status=400)
        raw_bytes = request.get_data(cache=False)
        if len(raw_bytes) > max_body_bytes:
            return None, self._json_error("Payload exceeds maximum allowed size", status=400)
        if not raw_bytes:
            return None, self._json_error("Request body must be a JSON object", status=400)
        try:
            payload = json.loads(
                raw_bytes.decode("utf-8"),
                parse_constant=_reject_non_finite_json,
                parse_float=_parse_finite_float,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return None, self._json_error("Request body must be valid finite JSON", status=400)
        if not isinstance(payload, dict):
            return None, self._json_error("Request body must be a JSON object", status=400)
        return payload, None

    def create_app(self) -> Flask:
        """Create and return the configured Flask application instance."""
        app = Flask(__name__)
        replay_body_limit = max(self._max_replay_bytes * 2, self._max_replay_bytes + 65536)
        app.config["MAX_CONTENT_LENGTH"] = replay_body_limit

        @app.get("/")
        def index() -> Response:
            return Response(_DASHBOARD_HTML, status=200, mimetype="text/html")

        @app.get("/api/state")
        def api_state() -> Response:
            payload = self._build_state_payload()
            return Response(
                json.dumps(payload, allow_nan=False),
                status=200,
                mimetype="application/json",
            )

        @app.get("/api/trees")
        def api_trees() -> Response:
            return Response(
                json.dumps({"trees": self.get_tree_topologies()}, allow_nan=False),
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
                    return self._json_error("max_events must be an integer", status=400)
                if parsed < 1:
                    return self._json_error("max_events must be >= 1", status=400)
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
            payload, err_resp = self._read_bounded_json_object(_MAX_SMALL_JSON_BYTES)
            if err_resp is not None or payload is None:
                return err_resp if err_resp is not None else self._json_error("Invalid JSON", status=400)
            ok, err = self._apply_control(payload)
            if not ok:
                return self._json_error(err, status=400)
            return Response(
                json.dumps({"status": "ok", "controls": self.get_controls()}, allow_nan=False),
                status=200,
                mimetype="application/json",
            )

        @app.post("/api/human/move")
        def api_human_move() -> Response:
            payload, err_resp = self._read_bounded_json_object(_MAX_SMALL_JSON_BYTES)
            if err_resp is not None or payload is None:
                return err_resp if err_resp is not None else self._json_error("Invalid JSON", status=400)
            if "direction" not in payload:
                return self._json_error("Missing required 'direction' field", status=400)

            agent_id = payload.get("agent_id", "pacman_0") if "agent_id" in payload else "pacman_0"
            turn = payload.get("turn")
            try:
                cmd = self.submit_move(
                    direction=payload["direction"],
                    agent_id=agent_id,
                    turn=turn,
                )
            except (TypeError, ValueError) as exc:
                return self._json_error(str(exc), status=400)

            return Response(
                json.dumps({"status": "ok", "command": to_json_dict(cmd)}, allow_nan=False),
                status=200,
                mimetype="application/json",
            )

        @app.post("/api/human/bid")
        def api_human_bid() -> Response:
            payload, err_resp = self._read_bounded_json_object(_MAX_SMALL_JSON_BYTES)
            if err_resp is not None or payload is None:
                return err_resp if err_resp is not None else self._json_error("Invalid JSON", status=400)
            if "amount" not in payload:
                return self._json_error("Missing required 'amount' field", status=400)

            agent_id = payload.get("agent_id", "pacman_0") if "agent_id" in payload else "pacman_0"
            accept_dutch = payload.get("accept_dutch", False) if "accept_dutch" in payload else False
            auction_id = payload.get("auction_id")
            turn = payload.get("turn")
            try:
                cmd = self.submit_bid(
                    amount=payload["amount"],
                    accept_dutch=accept_dutch,
                    auction_id=auction_id,
                    agent_id=agent_id,
                    turn=turn,
                )
            except (TypeError, ValueError) as exc:
                return self._json_error(str(exc), status=400)

            return Response(
                json.dumps({"status": "ok", "command": to_json_dict(cmd)}, allow_nan=False),
                status=200,
                mimetype="application/json",
            )

        @app.post("/api/replay/load")
        def api_replay_load() -> Response:
            payload, err_resp = self._read_bounded_json_object(replay_body_limit)
            if err_resp is not None or payload is None:
                return err_resp if err_resp is not None else self._json_error("Invalid JSON", status=400)
            if "jsonl" not in payload:
                return self._json_error("Missing required 'jsonl' field", status=400)

            jsonl_data = payload["jsonl"]
            if isinstance(jsonl_data, str):
                if len(jsonl_data.encode("utf-8")) > self._max_replay_bytes:
                    return self._json_error("Replay JSONL exceeds maximum allowed size", status=400)
            elif isinstance(jsonl_data, list):
                total_bytes = 0
                for item in jsonl_data:
                    if not isinstance(item, str):
                        return self._json_error("All entries in 'jsonl' array must be strings", status=400)
                    total_bytes += len(item.encode("utf-8"))
                    if total_bytes > self._max_replay_bytes:
                        return self._json_error("Replay JSONL exceeds maximum allowed size", status=400)
            else:
                return self._json_error("'jsonl' must be a string or list of strings", status=400)

            try:
                self.load_replay_jsonl(jsonl_data)
            except (TypeError, ValueError) as exc:
                return self._json_error(str(exc), status=400)

            meta_resp = self.get_replay_meta()
            return Response(
                json.dumps({"status": "ok", **meta_resp}, allow_nan=False),
                status=200,
                mimetype="application/json",
            )

        @app.get("/api/replay/meta")
        def api_replay_meta() -> Response:
            return Response(
                json.dumps(self.get_replay_meta(), allow_nan=False),
                status=200,
                mimetype="application/json",
            )

        @app.get("/api/replay/frame/<int:index>")
        def api_replay_frame(index: int) -> Response:
            with self._lock:
                if not self._replay_frames:
                    return self._json_error("No replay loaded", status=404)
                if index < 0 or index >= len(self._replay_frames):
                    return self._json_error(
                        f"Replay frame index {index} out of range (0..{len(self._replay_frames) - 1})",
                        status=404,
                    )
                frame = self._replay_frames[index]
            return Response(
                json.dumps(frame, allow_nan=False),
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
    assert issubclass(DashboardServer, HumanInputProtocol)
