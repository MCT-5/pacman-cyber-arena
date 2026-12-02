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
    AgentTelemetrySnapshot,
    AuctionOrderBook,
    AuctionResult,
    AuctionType,
    BehaviorProfile,
    Bid,
    Direction,
    GameConfig,
    GameEvent,
    GhostTelemetrySnapshot,
    HumanCommand,
    HumanInputProtocol,
    ID3DecisionTrace,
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
  <title>Pacman Market Survival // Cyber-Arena v2.2</title>
  <style>
    :root,
    [data-theme="paper"] {
      --bg: #F3EFE6;
      --bg-void: #E6E0D4;
      --panel: #FAF8F3;
      --panel-alt: #E6E0D4;
      --panel-hover: #DDD6C7;
      --text: #1C1917;
      --muted: #57534E;
      --border: #1C1917;
      --border-bright: #1C1917;
      --border-soft: #C7C0B3;
      --shadow-active: 2px 2px 0px #1C1917;
      --p0: #E03C1F;
      --p0-text: #B42810;
      --p1: #1D4ED8;
      --p2: #15803D;
      --p3: #9A3412;
      --danger: #7F1D1D;
      --auction-active: #F05238;
      --auction-plate: #1C1917;
      --badge-auction-bg: #1C1917;
      --badge-auction-fg: #FF6B4A;
      --coin-brass: #D97706;
      --emp: #5B21B6;
      --shield: #0F766E;
      --sonar: #1D4ED8;
      --power: #15803D;
      --scared: #0369A1;
      --status-ok: #116932;
      --status-warn: #9A3412;
      --status-bad: #B91C1C;
      --mode-live-bg: #1C1917;
      --mode-live-fg: #FAF8F3;
      --mode-live-border: #1C1917;
      --mode-human-bg: #FAF8F3;
      --mode-human-fg: #B45309;
      --mode-human-border: #B45309;
      --mode-replay-bg: #FAF8F3;
      --mode-replay-fg: #5B21B6;
      --mode-replay-border: #5B21B6;
      --pill-bg: #FAF8F3;
      --dead-stripe: rgba(28, 25, 23, 0.06);
      --lost-heart: #A8A29E;
      --ev-auction-bg: #FEF3C7;
      --ev-auction-fg: #78350F;
      --ev-ghost-bg: #DCFCE7;
      --ev-ghost-fg: #14532D;
      --ev-death-bg: #FEE2E2;
      --ev-death-fg: #7F1D1D;
      --ev-tax-bg: #FFEDD5;
      --ev-tax-fg: #7C2D12;
      --trace-bg: #FAF8F3;
      --svg-card-bg: #FAF8F3;
      --svg-card-alt: #F0ECE1;
      --svg-ink: #1C1917;
      --svg-ink-muted: #57534E;
      --svg-trace-idle: #A8A29E;
      --svg-trace-active: #E03C1F;
      --svg-leaf-active-bg: #1C1917;
      --svg-leaf-active-fg: #FAF8F3;
      --svg-header-band: #1C1917;
      --svg-header-fg: #FAF8F3;
      --sans: "Inter", "Helvetica Neue", Arial, sans-serif;
      --mono: "JetBrains Mono", "IBM Plex Mono", ui-monospace, monospace;
    }
    [data-theme="graphite"] {
      --bg: #111317;
      --bg-void: #181A1F;
      --panel: #1E2229;
      --panel-alt: #252A33;
      --panel-hover: #2E3440;
      --text: #F3EFE6;
      --muted: #A1A7B3;
      --border: #525864;
      --border-bright: #68707D;
      --border-soft: #343A46;
      --shadow-active: 2px 2px 0px #0B0D10;
      --p0: #F05238;
      --p0-text: #F87171;
      --p1: #60A5FA;
      --p2: #4ADE80;
      --p3: #F59E0B;
      --danger: #F87171;
      --auction-active: #F05238;
      --auction-plate: #FAF8F3;
      --badge-auction-bg: #0B0D10;
      --badge-auction-fg: #F05238;
      --coin-brass: #F59E0B;
      --emp: #A78BFA;
      --shield: #2DD4BF;
      --sonar: #60A5FA;
      --power: #4ADE80;
      --scared: #60A5FA;
      --status-ok: #4ADE80;
      --status-warn: #F59E0B;
      --status-bad: #F87171;
      --mode-live-bg: #252A33;
      --mode-live-fg: #F3EFE6;
      --mode-live-border: #68707D;
      --mode-human-bg: #252A33;
      --mode-human-fg: #F59E0B;
      --mode-human-border: #F59E0B;
      --mode-replay-bg: #252A33;
      --mode-replay-fg: #A78BFA;
      --mode-replay-border: #A78BFA;
      --pill-bg: #181A1F;
      --dead-stripe: rgba(243, 239, 230, 0.05);
      --lost-heart: #525864;
      --ev-auction-bg: #2A2418;
      --ev-auction-fg: #FDE68A;
      --ev-ghost-bg: #17281F;
      --ev-ghost-fg: #BBF7D0;
      --ev-death-bg: #2D181C;
      --ev-death-fg: #FECDD3;
      --ev-tax-bg: #2B2017;
      --ev-tax-fg: #FED7AA;
      --trace-bg: #181A1F;
      --svg-card-bg: #1E2229;
      --svg-card-alt: #252A34;
      --svg-ink: #E5E7EB;
      --svg-ink-muted: #94A3B8;
      --svg-trace-idle: #474D57;
      --svg-trace-active: #F05238;
      --svg-leaf-active-bg: #FAF8F3;
      --svg-leaf-active-fg: #111317;
      --svg-header-band: #334155;
      --svg-header-fg: #F8FAFC;
    }
    * { box-sizing: border-box; }
    [hidden] { display: none !important; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 13px;
    }
    .num {
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
    }
    /* Scrollbars */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: var(--bg-void); }
    ::-webkit-scrollbar-thumb { background: var(--border-soft); border-radius: 2px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--muted); }

    /* Top Command Bar */
    #top-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 6px 10px;
      padding: 6px 12px;
      min-height: 48px;
      height: auto;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      z-index: 10;
    }
    .brand-group {
      display: flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
    }
    .title {
      font-size: 0.9rem;
      font-weight: 800;
      letter-spacing: 0.08em;
      color: var(--text);
      text-transform: uppercase;
      white-space: nowrap;
    }
    .mode-badge {
      display: inline-flex;
      align-items: center;
      padding: 2px 7px;
      border-radius: 3px;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 0.68rem;
      font-weight: 700;
      letter-spacing: 0.08em;
      border: 1px solid var(--mode-live-border);
      color: var(--mode-live-fg);
      background: var(--mode-live-bg);
      white-space: nowrap;
    }
    .mode-badge.is-human {
      border-color: var(--mode-human-border);
      color: var(--mode-human-fg);
      background: var(--mode-human-bg);
    }
    .mode-badge.is-replay {
      border-color: var(--mode-replay-border);
      color: var(--mode-replay-fg);
      background: var(--mode-replay-bg);
    }
    .meta-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 5px;
    }
    .meta-pill {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 6px;
      border-radius: 2px;
      background: var(--panel-alt);
      border: 1px solid var(--border-soft);
      font-size: 0.72rem;
      color: var(--muted);
      white-space: nowrap;
    }
    .meta-pill strong {
      color: var(--text);
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-weight: 600;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px;
    }
    .ctrl-label {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 0.72rem;
      color: var(--muted);
      white-space: nowrap;
    }
    button, select, input[type="text"], input[type="number"] {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 2px;
      padding: 3px 7px;
      font-size: 0.73rem;
      font-family: var(--sans);
      transition: border-color 120ms ease, background 120ms ease;
    }
    button, select { cursor: pointer; }
    button:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }
    button:hover, select:hover {
      border-color: var(--p0);
      background: var(--panel-hover);
    }
    button.active {
      background: var(--text);
      border-color: var(--border);
      color: var(--panel);
      font-weight: 700;
      box-shadow: var(--shadow-active);
    }
    button.accent {
      border-color: var(--p3);
      color: var(--p3);
      font-weight: 600;
    }
    button.accent:hover {
      background: var(--text);
      color: var(--panel);
      border-color: var(--text);
      box-shadow: var(--shadow-active);
    }
    #btn-theme-toggle {
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-weight: 700;
      letter-spacing: 0.04em;
    }

    /* Bento Grid Layout */
    .bento-workspace {
      display: flex;
      flex-direction: column;
      gap: 10px;
      padding: 10px;
      min-height: 0;
      min-width: 0;
    }
    .center-zone { order: 1; }
    #leaderboard-panel { order: 2; }
    .inspector-zone { order: 3; }

    @media (min-width: 1100px) {
      body {
        display: grid;
        grid-template-rows: auto minmax(0, 1fr);
        height: 100vh;
        height: 100dvh;
        overflow: hidden;
      }
      #top-bar {
        flex-wrap: wrap;
        min-height: 48px;
        height: auto;
        padding: 6px 12px;
        gap: 6px 10px;
      }
      .bento-workspace {
        display: grid;
        grid-template-columns: 264px minmax(0, 1fr) 384px;
        gap: 10px;
        padding: 10px;
        min-height: 0;
        min-width: 0;
        overflow: hidden;
      }
      #leaderboard-panel { order: 0; }
      .center-zone { order: 0; }
      .inspector-zone { order: 0; }
    }
    @media (min-width: 1440px) {
      .bento-workspace {
        grid-template-columns: 280px minmax(0, 1fr) 420px;
        gap: 12px;
        padding: 12px;
      }
    }

    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 2px;
      padding: 9px 10px;
      min-height: 0;
      min-width: 0;
    }
    .panel h2 {
      margin: 0 0 8px 0;
      padding: 0 0 5px 8px;
      border-left: 3px solid var(--p0);
      border-bottom: 1px solid var(--border-soft);
      font-size: 0.76rem;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      padding: 1px 6px;
      border-radius: 3px;
      font-size: 0.69rem;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      background: var(--panel-alt);
      border: 1px solid var(--border-soft);
      color: var(--text);
      white-space: nowrap;
    }
    .muted { color: var(--muted); font-size: 0.76rem; }

    /* Left Leaderboard */
    #leaderboard-panel {
      display: flex;
      flex-direction: column;
      min-height: 0;
      min-width: 0;
      overflow: hidden;
    }
    .agents-list {
      flex: 1 1 0;
      min-height: 0;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 7px;
      padding-right: 2px;
    }
    .agent-card {
      background: var(--panel-alt);
      border: 1px solid var(--border-soft);
      border-left-width: 3px;
      border-radius: 2px;
      padding: 7px 8px;
      display: flex;
      flex-direction: column;
      gap: 5px;
      transition: border-color 120ms ease, background 120ms ease;
    }
    .agent-card:hover {
      background: var(--panel-hover);
    }
    .agent-card.is-focused {
      border-color: var(--agent-sig, var(--p0));
      outline: 1px solid var(--agent-sig, var(--p0));
      outline-offset: -1px;
    }
    .agent-card.is-dead {
      opacity: 0.68;
      background-image: repeating-linear-gradient(
        -45deg,
        transparent,
        transparent 6px,
        var(--dead-stripe) 6px,
        var(--dead-stripe) 12px
      );
    }
    .agent-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }
    .agent-id-wrap {
      display: flex;
      align-items: center;
      gap: 5px;
      min-width: 0;
    }
    .color-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      border: 1px solid var(--border);
      flex: 0 0 auto;
    }
    .rank-tag {
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 0.7rem;
      color: var(--muted);
    }
    .agent-name {
      font-weight: 700;
      font-size: 0.8rem;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .score-pill {
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--text);
    }
    .hearts {
      font-size: 0.82rem;
      letter-spacing: 1px;
      color: var(--p0);
    }
    .hearts .lost {
      color: var(--lost-heart);
    }
    .effect-row {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
    }
    .effect-pill {
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 0.66rem;
      font-weight: 600;
      padding: 1px 5px;
      border-radius: 3px;
      border: 1px solid var(--border-soft);
      background: var(--pill-bg);
    }
    .effect-power { color: var(--power); border-color: var(--power); }
    .effect-sonar { color: var(--sonar); border-color: var(--sonar); }
    .effect-emp { color: var(--emp); border-color: var(--emp); }
    .effect-shield { color: var(--shield); border-color: var(--shield); }
    .effect-bribe { color: var(--p3); border-color: var(--p3); }
    .btn-inspect {
      padding: 2px 7px;
      font-size: 0.69rem;
      border-color: var(--border);
    }
    .btn-inspect.is-active {
      border-color: var(--agent-sig, var(--p0));
      color: var(--agent-sig-text, var(--p0-text));
      background: var(--panel);
      font-weight: 700;
      box-shadow: var(--shadow-active);
    }

    /* Center Arena + Docks */
    .center-zone {
      display: flex;
      flex-direction: column;
      gap: 8px;
      min-height: 0;
      min-width: 0;
      overflow: hidden;
    }
    .maze-panel {
      flex: 1 1 0;
      min-height: 240px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .canvas-stage {
      flex: 1 1 0;
      min-height: 0;
      min-width: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      background: var(--bg-void);
      border: 1px solid var(--border);
      border-radius: 2px;
      overflow: hidden;
      padding: 4px;
    }
    #arena-canvas {
      display: block;
      image-rendering: crisp-edges;
    }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 6px;
      font-size: 0.71rem;
      font-weight: 600;
      color: var(--muted);
    }

    /* Conditional Bottom Docks */
    .dock-panel {
      flex: 0 0 auto;
      padding: 7px 10px;
    }
    .dock-grid {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 6px 8px;
    }
    .human-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px;
      min-width: 0;
      max-width: 100%;
    }
    .human-status-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      margin-top: 5px;
    }
    .keycap {
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
    }
    .keycap.is-queued {
      background: var(--text);
      border-color: var(--border);
      color: var(--panel);
      font-weight: 700;
      box-shadow: var(--shadow-active);
    }
    .space-action-btn {
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-weight: 700;
      border-color: var(--border);
      color: var(--muted);
      background: var(--panel-alt);
      padding: 4px 8px;
      font-size: 0.72rem;
      max-width: 100%;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .space-action-btn.is-ready {
      border-color: var(--status-ok);
      color: var(--status-ok);
      background: var(--ev-ghost-bg);
    }
    .space-action-btn.is-blocked {
      border-color: var(--status-bad);
      color: var(--status-bad);
      background: var(--ev-death-bg);
    }

    .replay-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      margin-top: 5px;
    }
    .slider-wrap {
      position: relative;
      flex: 1 1 180px;
      min-width: 140px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      gap: 2px;
    }
    #replay-slider {
      width: 100%;
      margin: 0;
      accent-color: var(--p0);
      position: relative;
      z-index: 2;
    }
    .replay-markers {
      position: relative;
      width: calc(100% - 14px);
      margin: 0 7px;
      height: 12px;
      pointer-events: none;
      z-index: 3;
    }
    .replay-marker {
      position: absolute;
      top: 0;
      width: 6px;
      height: 12px;
      border-radius: 2px;
      transform: translateX(-50%);
      pointer-events: auto;
      cursor: pointer;
      background: transparent;
    }
    .replay-marker::after {
      content: "";
      position: absolute;
      left: 1.5px;
      width: 3px;
      border-radius: 1px;
    }
    .replay-marker.is-auction::after { top: 1px; height: 6px; background: var(--coin-brass); }
    .replay-marker.is-life-loss::after { bottom: 1px; height: 6px; background: var(--p0); }

    /* Right Inspector Zone */
    .inspector-zone {
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-height: 0;
      min-width: 0;
      overflow: hidden;
    }
    .market-panel {
      flex: 0 1 39%;
      min-height: 150px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .auction-header-row {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 5px;
    }
    .auction-progress-bar {
      width: 100%;
      height: 6px;
      background: var(--bg-void);
      border: 1px solid var(--border);
      border-radius: 2px;
      overflow: hidden;
      margin-bottom: 6px;
      flex: 0 0 auto;
    }
    .auction-progress-fill {
      height: 100%;
      width: 0%;
      background: var(--auction-active);
      transition: width 140ms ease;
    }
    #order-book {
      flex: 0 0 auto;
      max-height: 52%;
      overflow-y: auto;
    }
    .bid-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 3px 6px;
      margin-top: 3px;
      border-radius: 2px;
      background: var(--panel-alt);
      border: 1px solid var(--border-soft);
      font-size: 0.74rem;
      font-variant-numeric: tabular-nums;
    }
    .event-ticker {
      flex: 1 1 0;
      min-height: 54px;
      overflow-y: auto;
      margin-top: 7px;
      padding-top: 6px;
      border-top: 1px solid var(--border-soft);
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .event-row {
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 0.7rem;
      padding: 3px 6px;
      border-radius: 2px;
      border-left: 3px solid var(--border);
      background: var(--panel-alt);
      color: var(--text);
      line-height: 1.25;
    }
    .event-row.ev-auction { border-left-color: var(--coin-brass); background: var(--ev-auction-bg); color: var(--ev-auction-fg); }
    .event-row.ev-ghost { border-left-color: var(--power); background: var(--ev-ghost-bg); color: var(--ev-ghost-fg); }
    .event-row.ev-death { border-left-color: var(--danger); background: var(--ev-death-bg); color: var(--ev-death-fg); }
    .event-row.ev-tax { border-left-color: var(--p3); background: var(--ev-tax-bg); color: var(--ev-tax-fg); }

    /* Bottom ID3 Inspector */
    .tree-panel {
      flex: 1 1 0;
      min-height: 190px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .tree-toolbar {
      flex: 0 0 auto;
      display: flex;
      flex-wrap: nowrap;
      align-items: center;
      gap: 4px;
      margin-bottom: 6px;
      min-width: 0;
    }
    #sel-tree-agent {
      max-width: 112px;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .tree-toolbar button, .tree-toolbar select {
      padding: 3px 6px;
      font-size: 0.72rem;
    }
    .tree-toolbar .ctrl-label {
      gap: 3px;
      font-size: 0.72rem;
    }
    .id3-breadcrumb {
      flex: 0 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px;
      padding: 4px 6px;
      margin-bottom: 6px;
      background: var(--bg-void);
      border: 1px solid var(--border-soft);
      border-radius: 2px;
      min-height: 26px;
      max-height: 42px;
      overflow-y: auto;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 0.69rem;
    }
    .crumb-chip {
      padding: 1px 5px;
      border-radius: 3px;
      background: var(--panel);
      border: 1px solid var(--border-soft);
      color: var(--text);
      font-variant-numeric: tabular-nums;
    }
    .crumb-chip.is-pred {
      border-color: var(--status-ok);
      color: var(--status-ok);
      font-weight: 700;
    }
    .tree-viewport {
      flex: 1 1 0;
      width: 100%;
      min-height: 140px;
      height: auto;
      overflow: hidden;
      background: var(--bg-void);
      border: 1px solid var(--border);
      border-radius: 2px;
      margin-bottom: 6px;
      cursor: grab;
      position: relative;
      user-select: none;
    }
    .tree-viewport.dragging { cursor: grabbing; }
    .tree-svg {
      width: 100%;
      height: 100%;
      display: block;
    }
    .tree-active-glow { filter: none; }
    #id3-panel {
      flex: 0 1 104px;
      min-height: 56px;
      overflow-y: auto;
    }
    @media (max-height: 780px), (max-width: 1440px) {
      .market-panel {
        max-height: 255px;
      }
    }
    @media (max-height: 780px) {
      .inspector-zone {
        gap: 8px;
      }
      #tree-viewport {
        min-height: 120px;
      }
      #id3-panel {
        flex: 0 1 84px;
        min-height: 56px;
      }
    }
    .trace-card {
      background: var(--panel-alt);
      border: 1px solid var(--border-soft);
      border-radius: 2px;
      padding: 6px 8px;
      margin-bottom: 6px;
      font-size: 0.74rem;
    }
    .trace-header {
      display: flex;
      justify-content: space-between;
      margin-bottom: 4px;
      font-weight: 700;
    }
    .trace-step {
      padding: 2px 5px;
      margin: 2px 0;
      border-left: 3px solid var(--emp);
      background: var(--trace-bg);
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      font-size: 0.69rem;
    }
  </style>
</head>
<body>
  <header id="top-bar">
    <div class="brand-group">
      <div class="title">Cyber-Arena v2.2</div>
      <span id="mode-badge" class="mode-badge">LIVE</span>
    </div>

    <div class="meta-bar">
      <span class="meta-pill">Match: <strong id="meta-match">-</strong></span>
      <span class="meta-pill">Seed: <strong id="meta-seed">-</strong></span>
      <span class="meta-pill">Turn: <strong id="meta-turn">0 / 300</strong></span>
      <span class="meta-pill">Supply: <strong id="meta-supply">0.0</strong></span>
      <span class="meta-pill">Coins: <strong id="meta-coins">0</strong></span>
      <span class="meta-pill">Status: <strong id="meta-status">RUNNING</strong></span>
    </div>

    <div class="controls">
      <button id="btn-pause" type="button">Pause</button>
      <button id="btn-resume" type="button" class="active">Resume</button>
      <label class="ctrl-label">Speed
        <select id="sel-speed">
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
          <option value="5">5x</option>
          <option value="10">10x</option>
        </select>
      </label>
      <label class="ctrl-label">Fog Focus
        <select id="sel-focus">
          <option value="all">All (Global)</option>
        </select>
      </label>
      <label class="ctrl-label" style="cursor:pointer;">
        <input id="toggle-heatmap" type="checkbox" checked /> Belief Heatmap [H]
      </label>
      <button id="btn-human-toggle" type="button">Human</button>
      <button id="btn-replay-toggle" type="button">Replay</button>
      <button id="btn-theme-toggle" type="button" title="Toggle Paper / Graphite Theme [T]">[T] <span id="theme-label">PAPER</span></button>
    </div>
  </header>

  <main class="bento-workspace">
    <!-- Left Column: Ranked Agent Leaderboard -->
    <aside id="leaderboard-panel" class="panel">
      <h2>
        <span>Agent Leaderboard</span>
        <span class="badge num" id="agent-count-badge">0</span>
      </h2>
      <div id="agents-list" class="agents-list">
        <div class="muted">Waiting for telemetry ticks...</div>
      </div>
    </aside>

    <!-- Center Column: HiDPI Arena Canvas + Conditional Docks -->
    <section class="center-zone">
      <div class="panel maze-panel">
        <h2>
          <span>Tactical Maze &amp; Pathing View</span>
          <span class="badge num" id="arena-dim-badge">R=4 FoV</span>
        </h2>
        <div id="canvas-stage" class="canvas-stage">
          <canvas id="arena-canvas" width="640" height="480"></canvas>
        </div>
        <div class="legend">
          <span>&#9632; Wall</span>
          <span style="color: var(--p3);">&#9679; Coin / Bribe</span>
          <span style="color: var(--p0-text);">&#9679; P0</span>
          <span style="color: var(--p1);">&#9679; P1</span>
          <span style="color: var(--p2);">&#9679; P2</span>
          <span style="color: var(--p3);">&#9679; P3</span>
          <span style="color: var(--danger);">&#9679; Chase Ghost</span>
          <span style="color: var(--scared);">&#9679; Scared Ghost</span>
        </div>
      </div>

      <section id="human-dock" class="panel dock-panel" aria-label="Human Controls" hidden>
        <div class="dock-grid">
          <div class="human-group">
            <strong style="color: var(--p0-text); font-size:0.76rem; text-transform:uppercase; letter-spacing:0.06em;">Human Controls</strong>
            <label class="ctrl-label">Agent
              <input id="human-agent-id" type="text" value="pacman_0" list="human-agent-list" style="width: 86px;" />
              <datalist id="human-agent-list"><option value="pacman_0"></option></datalist>
            </label>
            <button id="btn-move-n" class="keycap" type="button" data-dir="NORTH">W / &#8593;</button>
            <button id="btn-move-w" class="keycap" type="button" data-dir="WEST">A / &#8592;</button>
            <button id="btn-move-stop" class="keycap" type="button" data-dir="STOP">X</button>
            <button id="btn-move-e" class="keycap" type="button" data-dir="EAST">D / &#8594;</button>
            <button id="btn-move-s" class="keycap" type="button" data-dir="SOUTH">S / &#8595;</button>
          </div>
          <div class="human-group">
            <label class="ctrl-label">Bid
              <input id="human-bid-amount" class="num" type="number" min="0" step="1" value="20" style="width: 58px;" />
            </label>
            <button id="btn-human-bid" type="button" class="accent">Bid</button>
            <button id="btn-human-dutch" type="button" class="accent">Dutch</button>
            <button id="btn-space-action" type="button" class="space-action-btn">[Space] NO OPEN AUCTION</button>
          </div>
        </div>
        <div class="human-status-row">
          <span id="human-status" class="badge muted">WASD / Arrows</span>
        </div>
      </section>

      <section id="replay-dock" class="panel dock-panel" aria-label="Replay Scrubber" hidden>
        <div class="dock-grid">
          <strong style="color: var(--emp); font-size:0.78rem; text-transform:uppercase; letter-spacing:0.06em;">JSONL Replay Scrubber</strong>
          <div class="human-group">
            <input id="replay-file" type="file" accept=".jsonl,.txt" />
            <button id="btn-replay-live" type="button">Return to Live</button>
            <span id="replay-status" class="badge muted">LIVE STREAM</span>
          </div>
        </div>
        <div class="replay-row">
          <button id="btn-replay-prev" type="button">Prev</button>
          <button id="btn-replay-play" type="button">Play</button>
          <button id="btn-replay-next" type="button">Next</button>
          <div class="slider-wrap">
            <div id="replay-markers" class="replay-markers"></div>
            <input id="replay-slider" type="range" min="0" max="0" value="0" />
          </div>
          <span id="replay-counter" class="badge num">0 / 0</span>
        </div>
      </section>
    </section>

    <!-- Right Column: Auction Order Book + Event Ticker + ID3 Tree -->
    <aside class="inspector-zone">
      <section class="panel market-panel">
        <h2>
          <span>Auction Order Book</span>
          <span id="auction-mech-badge" class="badge">IDLE</span>
        </h2>
        <div id="auction-progress-bar" class="auction-progress-bar">
          <div id="auction-progress-fill" class="auction-progress-fill"></div>
        </div>
        <div id="order-book" class="muted">No active auction on this tick.</div>
        <div id="event-ticker" class="event-ticker" aria-label="Live Event Ticker">
          <div class="muted">Waiting for arena events...</div>
        </div>
      </section>

      <section class="panel tree-panel">
        <h2>
          <span>ID3 Decision Tree Trace</span>
          <span id="tree-zoom-label" class="badge num">100%</span>
        </h2>
        <div class="tree-toolbar">
          <select id="sel-tree-agent"></select>
          <button id="btn-tree-zoom-out" type="button" title="Zoom Out">-</button>
          <button id="btn-tree-zoom-in" type="button" title="Zoom In">+</button>
          <button id="btn-tree-reset" type="button">Fit</button>
          <label class="ctrl-label" style="cursor:pointer;">
            <input id="toggle-tree-focus" type="checkbox" /> Focus
          </label>
        </div>
        <div id="id3-breadcrumb" class="id3-breadcrumb">
          <span class="muted">No active ID3 rule path.</span>
        </div>
        <div id="tree-viewport" class="tree-viewport">
          <svg id="id3-tree-svg" class="tree-svg" viewBox="0 0 900 360" aria-label="ID3 Tree Visualization"></svg>
        </div>
        <div id="id3-panel" class="muted">Waiting for agent decision traces...</div>
      </section>
    </aside>
  </main>

  <script>
    const MAX_EVENT_ITEMS = 40;
    const THEME_PALETTES = {
      paper: {
        agents: ["#E03C1F", "#1D4ED8", "#15803D", "#B45309"],
        agentMap: {
          pacman_0: "#E03C1F",
          pacman_1: "#1D4ED8",
          pacman_2: "#15803D",
          pacman_3: "#B45309",
        },
        agentTextColors: ["#B42810", "#1D4ED8", "#116932", "#9A3412"],
        agentTextMap: {
          pacman_0: "#B42810",
          pacman_1: "#1D4ED8",
          pacman_2: "#116932",
          pacman_3: "#9A3412",
        },
        floorBg: "#E6E0D4",
        gridLine: "rgba(28, 25, 23, 0.10)",
        crosshair: "rgba(28, 25, 23, 0.22)",
        wallFill: "#292524",
        wallHatch: "rgba(250, 248, 243, 0.14)",
        wallBorder: "#1C1917",
        coinFill: "#D97706",
        coinStroke: "#1C1917",
        coinRim: "rgba(250, 248, 243, 0.85)",
        fogWash: "rgba(28, 25, 23, 0.22)",
        fogBorder: "#1C1917",
        ghostBeliefWash: "rgba(127, 29, 29, 0.14)",
        ghostBeliefInk: "#7F1D1D",
        rivalBeliefWash: "rgba(29, 78, 216, 0.12)",
        rivalBeliefInk: "#1D4ED8",
        pillBg: "#FAF8F3",
        pillBorder: "#1C1917",
        pillText: "#1C1917",
        bribeStroke: "#D97706",
        bribeFill: "#D97706",
        scaredA: "#0369A1",
        scaredB: "#1D4ED8",
        chaseGhost: "#7F1D1D",
        ghostStroke: "#1C1917",
        ghostEyeWhite: "#FAF8F3",
        ghostPupil: "#1C1917",
        sonarRing: "#1D4ED8",
        shieldRing: "#0F766E",
        powerRing: "#15803D",
        empRing: "#5B21B6",
        pacStroke: "#1C1917",
        sightTickColor: "#1C1917",
        waitingText: "#57534E",
        treeBgText: "#57534E",
        treeEdgeIdle: "#A8A29E",
        treeEdgeActive: "#E03C1F",
        treePillBg: "#FAF8F3",
        treePillTextIdle: "#57534E",
        treePillTextActive: "#1C1917",
        treeCardBg: "#FAF8F3",
        treeCardAlt: "#F0ECE1",
        treeInk: "#1C1917",
        treeMuted: "#57534E",
        treeHeaderIdle: "#1C1917",
        treeHeaderActive: "#C22E14",
        treeHeaderFg: "#FAF8F3",
        treeHeaderActiveFg: "#FAF8F3",
        treeLeafActiveBg: "#1C1917",
        treeLeafActiveFg: "#FAF8F3",
      },
      graphite: {
        agents: ["#F05238", "#60A5FA", "#4ADE80", "#F59E0B"],
        agentMap: {
          pacman_0: "#F05238",
          pacman_1: "#60A5FA",
          pacman_2: "#4ADE80",
          pacman_3: "#F59E0B",
        },
        agentTextColors: ["#F87171", "#60A5FA", "#4ADE80", "#F59E0B"],
        agentTextMap: {
          pacman_0: "#F87171",
          pacman_1: "#60A5FA",
          pacman_2: "#4ADE80",
          pacman_3: "#F59E0B",
        },
        floorBg: "#181A1F",
        gridLine: "rgba(243, 239, 230, 0.07)",
        crosshair: "rgba(243, 239, 230, 0.16)",
        wallFill: "#2A2E35",
        wallHatch: "rgba(250, 248, 243, 0.09)",
        wallBorder: "#68707D",
        coinFill: "#F59E0B",
        coinStroke: "#0B0D10",
        coinRim: "rgba(250, 248, 243, 0.78)",
        fogWash: "rgba(10, 12, 16, 0.62)",
        fogBorder: "#68707D",
        ghostBeliefWash: "rgba(248, 113, 113, 0.18)",
        ghostBeliefInk: "#F87171",
        rivalBeliefWash: "rgba(96, 165, 250, 0.16)",
        rivalBeliefInk: "#60A5FA",
        pillBg: "#111317",
        pillBorder: "#68707D",
        pillText: "#F3EFE6",
        bribeStroke: "#F59E0B",
        bribeFill: "#F59E0B",
        scaredA: "#60A5FA",
        scaredB: "#93C5FD",
        chaseGhost: "#F87171",
        ghostStroke: "#0B0D10",
        ghostEyeWhite: "#F3EFE6",
        ghostPupil: "#111317",
        sonarRing: "#60A5FA",
        shieldRing: "#2DD4BF",
        powerRing: "#4ADE80",
        empRing: "#A78BFA",
        pacStroke: "#0B0D10",
        sightTickColor: null,
        waitingText: "#A1A7B3",
        treeBgText: "#94A3B8",
        treeEdgeIdle: "#474D57",
        treeEdgeActive: "#F05238",
        treePillBg: "#1E2229",
        treePillTextIdle: "#94A3B8",
        treePillTextActive: "#F3EFE6",
        treeCardBg: "#1E2229",
        treeCardAlt: "#252A34",
        treeInk: "#E5E7EB",
        treeMuted: "#94A3B8",
        treeHeaderIdle: "#334155",
        treeHeaderActive: "#F05238",
        treeHeaderFg: "#F8FAFC",
        treeHeaderActiveFg: "#111317",
        treeLeafActiveBg: "#FAF8F3",
        treeLeafActiveFg: "#111317",
      },
    };

    const state = {
      theme: "paper",
      layout: null,
      config: null,
      tick: null,
      pendingTick: null,
      liveTick: null,
      summary: null,
      trees: {},
      controls: { paused: false, speed: 1.0, focus_agent_id: null },
      showHeatmap: true,
      humanMode: false,
      humanAgents: [],
      showHumanDock: false,
      showReplayDock: false,
      humanQueuedDir: null,
      inspectedAgentId: null,
      replayMode: false,
      replayMeta: null,
      replayMarkers: [],
      replayMarkersSig: "",
      replayIndex: 0,
      replayPlaying: false,
      replayTimer: null,
      replayRemainingCoins: null,
      lastFacing: {},
      collectedCoins: new Set(),
      lastMatchId: null,
      lastTurn: null,
      stageSize: { width: 0, height: 0 },
      lastDimBadgeText: "",
      auctionTracker: null,
      eventBuffer: [],
      seenEventKeys: new Set(),
      wallCacheCanvas: null,
      wallCacheKey: "",
      dirty: { maze: true, hud: true, tree: true },
      treeView: {
        treeKey: null,
        worldW: 900,
        worldH: 360,
        vx: 0,
        vy: 0,
        vw: 900,
        vh: 360,
        userAdjusted: false,
        focusActive: false,
        dragging: false,
        dragClientX: 0,
        dragClientY: 0,
        dragStartVx: 0,
        dragStartVy: 0,
      },
    };

    function getCanvasPalette() {
      return THEME_PALETTES[state.theme] || THEME_PALETTES.paper;
    }

    function applyThemeToDOM() {
      document.documentElement.dataset.theme = state.theme;
      const lbl = document.getElementById("theme-label");
      if (lbl) lbl.textContent = state.theme === "graphite" ? "GRAPHITE" : "PAPER";
      const btn = document.getElementById("btn-theme-toggle");
      if (btn) btn.classList.toggle("active", state.theme === "graphite");
    }

    function initTheme() {
      try {
        const saved = localStorage.getItem("cyber_arena_theme");
        if (saved === "paper" || saved === "graphite") {
          state.theme = saved;
        }
      } catch (_) {}
      applyThemeToDOM();
    }

    function toggleTheme() {
      state.theme = state.theme === "paper" ? "graphite" : "paper";
      try {
        localStorage.setItem("cyber_arena_theme", state.theme);
      } catch (_) {}
      applyThemeToDOM();
      state.wallCacheKey = "";
      state.wallCacheCanvas = null;
      state.dirty.maze = true;
      state.dirty.hud = true;
      state.dirty.tree = true;
    }

    initTheme();

    function _resolveAgentPaletteColor(agentId, index, colorMap, colorList) {
      if (agentId && colorMap && Object.prototype.hasOwnProperty.call(colorMap, agentId)) {
        return colorMap[agentId];
      }
      const m = String(agentId || "").match(/([0-9]+)$/);
      const parsed = m ? parseInt(m[1].slice(-4), 10) : Number(index || 0);
      const idx = Number.isFinite(parsed) ? parsed : 0;
      return colorList[((idx % 4) + 4) % 4];
    }

    function getAgentColor(agentId, index = 0) {
      const pal = getCanvasPalette();
      return _resolveAgentPaletteColor(agentId, index, pal.agentMap, pal.agents);
    }

    function getAgentTextColor(agentId, index = 0) {
      const pal = getCanvasPalette();
      return _resolveAgentPaletteColor(
        agentId,
        index,
        pal.agentTextMap || pal.agentMap,
        pal.agentTextColors || pal.agents
      );
    }

    function makeEl(tag, text = null, className = null) {
      const el = document.createElement(tag);
      if (className) el.className = className;
      if (text !== null && text !== undefined) el.textContent = String(text);
      return el;
    }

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

    function computeOfficialScore(agent) {
      if (typeof agent.score === "number" && Number.isFinite(agent.score)) {
        return agent.score;
      }
      return Number(agent.wallet || 0) + 0.3 * Number(agent.turns_survived || 0) + 10 * Number(agent.lives || 0);
    }

    function createItemGlyphSVG(itemType) {
      const ns = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(ns, "svg");
      svg.setAttribute("width", "22");
      svg.setAttribute("height", "22");
      svg.setAttribute("viewBox", "0 0 24 24");
      svg.setAttribute("aria-hidden", "true");

      const bg = document.createElementNS(ns, "rect");
      bg.setAttribute("x", "1");
      bg.setAttribute("y", "1");
      bg.setAttribute("width", "22");
      bg.setAttribute("height", "22");
      bg.setAttribute("rx", "2");
      bg.setAttribute("fill", "var(--svg-card-bg)");
      bg.setAttribute("stroke", "var(--svg-ink)");
      bg.setAttribute("stroke-width", "1.5");
      svg.appendChild(bg);

      if (itemType === "POWER_PELLET") {
        const c = document.createElementNS(ns, "circle");
        c.setAttribute("cx", "12");
        c.setAttribute("cy", "12");
        c.setAttribute("r", "5.5");
        c.setAttribute("fill", "var(--power)");
        c.setAttribute("stroke", "var(--svg-ink)");
        c.setAttribute("stroke-width", "1.2");
        svg.appendChild(c);
      } else if (itemType === "EXTRA_LIFE") {
        const p = document.createElementNS(ns, "path");
        p.setAttribute("d", "M12 18.5 L5.8 12.6 A3.8 3.8 0 0 1 11.4 7.5 L12 8.2 L12.6 7.5 A3.8 3.8 0 0 1 18.2 12.6 Z");
        p.setAttribute("fill", "var(--p0)");
        p.setAttribute("stroke", "var(--svg-ink)");
        p.setAttribute("stroke-width", "1");
        svg.appendChild(p);
      } else if (itemType === "SONAR_RADAR") {
        for (const r of ["2.6", "5.5", "8.2"]) {
          const ring = document.createElementNS(ns, "circle");
          ring.setAttribute("cx", "12");
          ring.setAttribute("cy", "12");
          ring.setAttribute("r", r);
          ring.setAttribute("fill", "none");
          ring.setAttribute("stroke", "var(--sonar)");
          ring.setAttribute("stroke-width", "1.5");
          svg.appendChild(ring);
        }
      } else if (itemType === "GHOST_BRIBE") {
        const c = document.createElementNS(ns, "circle");
        c.setAttribute("cx", "12");
        c.setAttribute("cy", "12");
        c.setAttribute("r", "6.8");
        c.setAttribute("fill", "none");
        c.setAttribute("stroke", "var(--coin-brass)");
        c.setAttribute("stroke-width", "1.8");
        svg.appendChild(c);
        const t = document.createElementNS(ns, "text");
        t.setAttribute("x", "12");
        t.setAttribute("y", "15.5");
        t.setAttribute("text-anchor", "middle");
        t.setAttribute("fill", "var(--svg-ink)");
        t.setAttribute("font-size", "10");
        t.setAttribute("font-weight", "700");
        t.textContent = "$";
        svg.appendChild(t);
      } else {
        const bolt = document.createElementNS(ns, "path");
        bolt.setAttribute("d", "M13 4 L7 13 H12 L11 20 L17 11 H12 Z");
        bolt.setAttribute("fill", "var(--emp)");
        bolt.setAttribute("stroke", "var(--svg-ink)");
        bolt.setAttribute("stroke-width", "0.9");
        svg.appendChild(bolt);
      }
      return svg;
    }

    function pushTickEvents(tick) {
      if (!tick || !Array.isArray(tick.events) || tick.events.length === 0) return;
      const noisy = new Set(["TICK_COMPLETED", "COIN_COLLECTED"]);
      for (const ev of tick.events) {
        const evType = String(ev.event_type || "");
        if (noisy.has(evType)) continue;
        const turn = Number(ev.turn ?? tick.turn ?? 0);
        const aid = ev.agent_id ? String(ev.agent_id) : "";
        const msg = String(ev.message || "");
        const key = `${turn}|${evType}|${aid}|${msg}`;
        if (state.seenEventKeys.has(key)) continue;
        state.seenEventKeys.add(key);
        if (state.seenEventKeys.size > 300) {
          const first = state.seenEventKeys.values().next().value;
          state.seenEventKeys.delete(first);
        }
        state.eventBuffer.unshift({ turn, event_type: evType, agent_id: aid, message: msg });
        if (state.eventBuffer.length > MAX_EVENT_ITEMS) {
          state.eventBuffer.length = MAX_EVENT_ITEMS;
        }
      }
    }

    function updateTrackingFromTick(tick) {
      if (!tick) return;
      if (tick.match_id && tick.match_id !== state.lastMatchId) {
        state.lastMatchId = tick.match_id;
        state.lastTurn = tick.turn ?? null;
        state.humanQueuedDir = null;
        state.collectedCoins.clear();
        state.lastFacing = {};
        state.auctionTracker = null;
      } else {
        if (tick.turn !== state.lastTurn) {
          state.humanQueuedDir = null;
          state.lastTurn = tick.turn;
        }
        if (Number(tick.turn) === 0) {
          state.collectedCoins.clear();
        }
      }
      for (const a of tick.agents || []) {
        if (a.move && a.move !== "STOP") {
          state.lastFacing[a.agent_id] = a.move;
        } else if (!state.lastFacing[a.agent_id]) {
          state.lastFacing[a.agent_id] = "EAST";
        }
        if (a.alive && a.position) {
          state.collectedCoins.add(posKey(a.position));
        }
      }
      const ob = tick.auction_order_book || null;
      if (!ob) {
        state.auctionTracker = null;
      } else if (!state.auctionTracker || state.auctionTracker.auctionId !== ob.auction_id) {
        const cfg = state.config || {};
        const maxTicks = ob.auction_type === "DUTCH"
          ? Number(cfg.dutch_duration_ticks || 5)
          : Number(cfg.vickrey_window_ticks || 1);
        state.auctionTracker = {
          auctionId: ob.auction_id,
          startPrice: Number(ob.current_price || ob.reserve_price || 1),
          startTurn: Number(tick.turn || 0),
          maxTicks: Math.max(1, maxTicks),
        };
      }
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
        state.dirty.maze = true;
        state.dirty.hud = true;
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
        state.humanQueuedDir = direction;
        state.dirty.hud = true;
        statusEl.textContent = `Move: ${direction} (${agentId})`;
        statusEl.style.color = "var(--status-ok)";
      } else {
        state.humanQueuedDir = null;
        state.dirty.hud = true;
        const err = await res.json().catch(() => ({ error: "Move rejected" }));
        statusEl.textContent = err.error || "Move rejected";
        statusEl.style.color = "var(--status-bad)";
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
        statusEl.style.color = "var(--status-warn)";
      } else {
        const err = await res.json().catch(() => ({ error: "Bid rejected" }));
        statusEl.textContent = err.error || "Bid rejected";
        statusEl.style.color = "var(--status-bad)";
      }
    }

    function syncControlUI() {
      const pauseBtn = document.getElementById("btn-pause");
      const resumeBtn = document.getElementById("btn-resume");
      const statusEl = document.getElementById("meta-status");
      pauseBtn.classList.toggle("active", Boolean(state.controls.paused));
      resumeBtn.classList.toggle("active", !state.controls.paused);
      statusEl.textContent = state.replayMode ? "REPLAY" : (state.controls.paused ? "PAUSED" : "RUNNING");

      const modeBadge = document.getElementById("mode-badge");
      modeBadge.classList.remove("is-human", "is-replay");
      if (state.replayMode) {
        modeBadge.textContent = "REPLAY";
        modeBadge.classList.add("is-replay");
      } else if (state.humanMode) {
        modeBadge.textContent = "HUMAN PLAY";
        modeBadge.classList.add("is-human");
      } else {
        modeBadge.textContent = "LIVE";
      }

      const humanDock = document.getElementById("human-dock");
      humanDock.hidden = !(state.humanMode || state.showHumanDock);
      document.getElementById("btn-human-toggle").classList.toggle("active", !humanDock.hidden);

      const replayDock = document.getElementById("replay-dock");
      replayDock.hidden = !(state.replayMode || state.showReplayDock);
      document.getElementById("btn-replay-toggle").classList.toggle("active", !replayDock.hidden);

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
      if (state.inspectedAgentId && [...treeSel.options].some(o => o.value === state.inspectedAgentId)) {
        treeSel.value = state.inspectedAgentId;
      } else if (state.controls.focus_agent_id && [...treeSel.options].some(o => o.value === state.controls.focus_agent_id)) {
        treeSel.value = state.controls.focus_agent_id;
      } else if (prevTreeVal && [...treeSel.options].some(o => o.value === prevTreeVal)) {
        treeSel.value = prevTreeVal;
      }
      focusSel.value = state.controls.focus_agent_id || "all";

      if (state.humanAgents.length > 0) {
        const inputEl = document.getElementById("human-agent-id");
        if (!state.humanAgents.includes(inputEl.value)) {
          inputEl.value = state.humanAgents[0];
        }
      }
      for (const btn of document.querySelectorAll("[data-dir]")) {
        btn.classList.toggle("is-queued", btn.getAttribute("data-dir") === state.humanQueuedDir);
      }
    }

    function buildWallCache(layout, tileSize, dpr) {
      const pal = getCanvasPalette();
      const rows = layout.height;
      const cols = layout.width;
      const key = `${state.theme}:${layout.layout_name || ""}:${rows}x${cols}:${tileSize}:${dpr}`;
      if (state.wallCacheCanvas && state.wallCacheKey === key) {
        return state.wallCacheCanvas;
      }
      const off = document.createElement("canvas");
      off.width = Math.round(cols * tileSize * dpr);
      off.height = Math.round(rows * tileSize * dpr);
      const octx = off.getContext("2d");
      octx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Layer 1: Architectural floor + faint gridlines + 5-tile drafting crosshairs
      octx.fillStyle = pal.floorBg;
      octx.fillRect(0, 0, cols * tileSize, rows * tileSize);
      octx.strokeStyle = pal.gridLine;
      octx.lineWidth = 1;
      octx.beginPath();
      for (let r = 0; r <= rows; r++) {
        octx.moveTo(0, r * tileSize);
        octx.lineTo(cols * tileSize, r * tileSize);
      }
      for (let c = 0; c <= cols; c++) {
        octx.moveTo(c * tileSize, 0);
        octx.lineTo(c * tileSize, rows * tileSize);
      }
      octx.stroke();

      if (tileSize >= 18) {
        octx.strokeStyle = pal.crosshair;
        octx.lineWidth = 1;
        octx.beginPath();
        for (let r = 5; r < rows; r += 5) {
          for (let c = 5; c < cols; c += 5) {
            const cx = c * tileSize;
            const cy = r * tileSize;
            octx.moveTo(cx - 3, cy);
            octx.lineTo(cx + 3, cy);
            octx.moveTo(cx, cy - 3);
            octx.lineTo(cx, cy + 3);
          }
        }
        octx.stroke();
      }

      // Layer 2: Clipped wall union + 45-deg blueprint hatching + crisp perimeter border
      octx.fillStyle = pal.wallFill;
      octx.save();
      octx.beginPath();
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          if (layout.walls[r][c]) {
            octx.rect(c * tileSize, r * tileSize, tileSize, tileSize);
          }
        }
      }
      octx.fill();
      octx.clip();

      const totalW = cols * tileSize;
      const totalH = rows * tileSize;
      const hatchStep = Math.max(5, Math.round(tileSize * 0.28));
      octx.strokeStyle = pal.wallHatch;
      octx.lineWidth = 1;
      octx.beginPath();
      for (let d = -totalH; d < totalW + totalH; d += hatchStep) {
        octx.moveTo(d, totalH);
        octx.lineTo(d + totalH, 0);
      }
      octx.stroke();
      octx.restore();

      octx.strokeStyle = pal.wallBorder;
      octx.lineWidth = Math.max(1.3, tileSize * 0.065);
      octx.beginPath();
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          if (!layout.walls[r][c]) continue;
          const x = c * tileSize;
          const y = r * tileSize;
          if (r > 0 && !layout.walls[r - 1][c]) { octx.moveTo(x, y); octx.lineTo(x + tileSize, y); }
          if (r + 1 < rows && !layout.walls[r + 1][c]) { octx.moveTo(x, y + tileSize); octx.lineTo(x + tileSize, y + tileSize); }
          if (c > 0 && !layout.walls[r][c - 1]) { octx.moveTo(x, y); octx.lineTo(x, y + tileSize); }
          if (c + 1 < cols && !layout.walls[r][c + 1]) { octx.moveTo(x + tileSize, y); octx.lineTo(x + tileSize, y + tileSize); }
        }
      }
      octx.stroke();

      state.wallCacheCanvas = off;
      state.wallCacheKey = key;
      return off;
    }

    function drawHeatmapBadgePill(ctx, cx, cy, label, accentColor = null) {
      const pal = getCanvasPalette();
      ctx.font = "700 9px 'JetBrains Mono', ui-monospace, monospace";
      const tw = ctx.measureText(label).width;
      const pw = tw + 6;
      const ph = 12;
      const rx = cx - pw / 2;
      const ry = cy - ph / 2;
      ctx.fillStyle = pal.pillBg;
      ctx.fillRect(rx, ry, pw, ph);
      ctx.strokeStyle = accentColor || pal.pillBorder;
      ctx.lineWidth = 1;
      ctx.strokeRect(rx, ry, pw, ph);
      ctx.fillStyle = pal.pillText;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, cx, cy + 0.5);
    }

    function renderHeatmap(ctx, tick, tileSize, focusId) {
      if (!state.showHeatmap || !tick || !Array.isArray(tick.agents)) return;
      const pal = getCanvasPalette();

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
        const p = Number(prob);
        const hx = pos.col * tileSize + 1;
        const hy = pos.row * tileSize + 1;
        const hw = tileSize - 2;
        ctx.fillStyle = pal.ghostBeliefWash;
        ctx.fillRect(hx, hy, hw, hw);
        ctx.save();
        ctx.beginPath();
        ctx.rect(hx, hy, hw, hw);
        ctx.clip();
        ctx.strokeStyle = pal.ghostBeliefInk;
        ctx.globalAlpha = Math.min(0.85, 0.3 + p * 0.55);
        ctx.lineWidth = 1;
        const step = Math.max(5, Math.round(hw * 0.28));
        ctx.beginPath();
        for (let d = -hw; d < hw * 2; d += step) {
          ctx.moveTo(hx + d, hy + hw);
          ctx.lineTo(hx + d + hw, hy);
          ctx.moveTo(hx + d, hy);
          ctx.lineTo(hx + d + hw, hy + hw);
        }
        ctx.stroke();
        ctx.restore();
        ctx.strokeStyle = pal.ghostBeliefInk;
        ctx.lineWidth = 1;
        ctx.strokeRect(hx, hy, hw, hw);
        if (p >= 0.15 && tileSize >= 24) {
          drawHeatmapBadgePill(ctx, (pos.col + 0.5) * tileSize, (pos.row + 0.5) * tileSize, `${Math.round(p * 100)}%`, pal.ghostBeliefInk);
        }
      }

      for (const [k, prob] of rivalMap.entries()) {
        if (prob <= 0.005) continue;
        const pos = parsePosKey(k);
        if (!pos) continue;
        const p = Number(prob);
        const hx = pos.col * tileSize + 2;
        const hy = pos.row * tileSize + 2;
        const hw = tileSize - 4;
        const bLen = Math.max(3, hw * 0.28);
        ctx.fillStyle = pal.rivalBeliefWash;
        ctx.fillRect(hx, hy, hw, hw);
        ctx.save();
        ctx.strokeStyle = pal.rivalBeliefInk;
        ctx.globalAlpha = Math.min(0.95, 0.45 + p * 0.5);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(hx, hy + bLen); ctx.lineTo(hx, hy); ctx.lineTo(hx + bLen, hy);
        ctx.moveTo(hx + hw - bLen, hy); ctx.lineTo(hx + hw, hy); ctx.lineTo(hx + hw, hy + bLen);
        ctx.moveTo(hx + hw, hy + hw - bLen); ctx.lineTo(hx + hw, hy + hw); ctx.lineTo(hx + hw - bLen, hy + hw);
        ctx.moveTo(hx + bLen, hy + hw); ctx.lineTo(hx, hy + hw); ctx.lineTo(hx, hy + hw - bLen);
        ctx.stroke();
        ctx.restore();
        if (p >= 0.15 && tileSize >= 24 && !ghostMap.has(k)) {
          drawHeatmapBadgePill(ctx, (pos.col + 0.5) * tileSize, (pos.row + 0.5) * tileSize, `${Math.round(p * 100)}%`, pal.rivalBeliefInk);
        }
      }
      ctx.textAlign = "start";
      ctx.textBaseline = "alphabetic";
    }

    function resizeAndDrawCanvas(layout) {
      const canvas = document.getElementById("arena-canvas");
      const stage = document.getElementById("canvas-stage");
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rows = layout.height;
      const cols = layout.width;

      if (state.stageSize.width <= 0 && stage) {
        const rect = stage.getBoundingClientRect();
        state.stageSize.width = Number(rect.width || 0);
        state.stageSize.height = Number(rect.height || 0);
      }

      const availW = state.stageSize.width > 40 ? state.stageSize.width - 10 : 680;
      const availH = window.innerWidth < 1100
        ? Math.min(window.innerHeight * 0.62, Math.max(320, availW * (rows / Math.max(1, cols))))
        : (state.stageSize.height > 40 ? state.stageSize.height - 10 : 480);

      const tileSize = Math.max(10, Math.min(44, Math.floor(Math.min(availW / cols, availH / rows))));
      const targetW = cols * tileSize;
      const targetH = rows * tileSize;
      const backingW = Math.round(targetW * dpr);
      const backingH = Math.round(targetH * dpr);
      if (canvas.width !== backingW || canvas.height !== backingH) {
        canvas.style.width = `${targetW}px`;
        canvas.style.height = `${targetH}px`;
        canvas.width = backingW;
        canvas.height = backingH;
      }
      const nextBadge = `${cols}x${rows} // R=4 FoV`;
      if (state.lastDimBadgeText !== nextBadge) {
        const dimBadge = document.getElementById("arena-dim-badge");
        if (dimBadge) dimBadge.textContent = nextBadge;
        state.lastDimBadgeText = nextBadge;
      }
      return { canvas, dpr, rows, cols, tileSize, targetW, targetH };
    }

    function renderMaze(ts = 0) {
      const canvas = document.getElementById("arena-canvas");
      const ctx = canvas.getContext("2d");
      const layout = state.layout;
      const tick = state.tick;
      const pal = getCanvasPalette();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      if (!layout || !layout.walls || layout.walls.length === 0) {
        const w = 640;
        const h = 420;
        if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
          canvas.style.width = `${w}px`;
          canvas.style.height = `${h}px`;
          canvas.width = w * dpr;
          canvas.height = h * dpr;
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = pal.floorBg;
        ctx.fillRect(0, 0, w, h);
        ctx.fillStyle = pal.waitingText;
        ctx.font = "13px 'JetBrains Mono', ui-monospace, monospace";
        ctx.fillText("Waiting for StaticMazeLayout...", 24, 40);
        return;
      }

      const { rows, cols, tileSize, targetW, targetH } = resizeAndDrawCanvas(layout);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Layers 1 & 2: Cached Floor & Hatched Blueprint Walls
      const wallCache = buildWallCache(layout, tileSize, dpr);
      ctx.drawImage(wallCache, 0, 0, targetW, targetH);

      let fogSet = null;
      const focusId = state.controls.focus_agent_id;
      if (focusId && tick && tick.agents) {
        const focused = tick.agents.find(a => a.agent_id === focusId);
        if (focused && Array.isArray(focused.visible_tiles)) {
          fogSet = new Set(focused.visible_tiles.map(posKey));
        }
      }

      // Layer 3: Minted brass/gold coin discs with ink stroke & upper-left specular rim
      let coinSource = layout.initial_coins;
      if (state.replayMode && Array.isArray(state.replayRemainingCoins) &&
          (state.replayRemainingCoins.length > 0 || (tick && tick.remaining_coins === 0))) {
        coinSource = state.replayRemainingCoins;
      }
      if (Array.isArray(coinSource)) {
        const useCollectedFilter = !state.replayMode && tick && tick.remaining_coins < coinSource.length;
        for (const coin of coinSource) {
          const ck = posKey(coin);
          if (useCollectedFilter && state.collectedCoins.has(ck)) continue;
          if (fogSet && !fogSet.has(ck)) continue;
          const cx = (coin.col + 0.5) * tileSize;
          const cy = (coin.row + 0.5) * tileSize;
          const baseR = Math.max(2.4, tileSize * 0.17);

          ctx.fillStyle = pal.coinFill;
          ctx.beginPath();
          ctx.arc(cx, cy, baseR, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = pal.coinStroke;
          ctx.lineWidth = 1.5;
          ctx.stroke();

          if (tileSize >= 16) {
            ctx.strokeStyle = pal.coinRim;
            ctx.lineWidth = Math.max(1, baseR * 0.24);
            ctx.beginPath();
            ctx.arc(cx, cy, baseR * 0.62, Math.PI * 1.05, Math.PI * 1.62);
            ctx.stroke();
          }
        }
      }

      // Layer 4: Vellum R=4 Fog-of-War wash + dashed FoV contour border
      if (fogSet) {
        ctx.fillStyle = pal.fogWash;
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            if (!layout.walls[r][c] && !fogSet.has(`${r},${c}`)) {
              ctx.fillRect(c * tileSize, r * tileSize, tileSize, tileSize);
            }
          }
        }
        ctx.save();
        ctx.strokeStyle = pal.fogBorder;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (const key of fogSet) {
          const p = parsePosKey(key);
          if (!p) continue;
          const { row: r, col: c } = p;
          if (layout.walls[r] && layout.walls[r][c]) continue;
          const x = c * tileSize;
          const y = r * tileSize;
          if (r > 0 && !layout.walls[r - 1][c] && !fogSet.has(`${r - 1},${c}`)) { ctx.moveTo(x, y); ctx.lineTo(x + tileSize, y); }
          if (r + 1 < rows && !layout.walls[r + 1][c] && !fogSet.has(`${r + 1},${c}`)) { ctx.moveTo(x, y + tileSize); ctx.lineTo(x + tileSize, y + tileSize); }
          if (c > 0 && !layout.walls[r][c - 1] && !fogSet.has(`${r},${c - 1}`)) { ctx.moveTo(x, y); ctx.lineTo(x, y + tileSize); }
          if (c + 1 < cols && !layout.walls[r][c + 1] && !fogSet.has(`${r},${c + 1}`)) { ctx.moveTo(x + tileSize, y); ctx.lineTo(x + tileSize, y + tileSize); }
        }
        ctx.stroke();
        ctx.restore();
      }

      if (!tick) return;

      // Layer 5: Architectural Belief Heatmap
      renderHeatmap(ctx, tick, tileSize, focusId);

      // Layer 6: Animated dashed planned_path + waypoint reticle + bribe_path
      (tick.agents || []).forEach((agent, idx) => {
        if (!agent.alive || !Array.isArray(agent.planned_path) || agent.planned_path.length === 0) return;
        if (focusId && agent.agent_id !== focusId && fogSet && !fogSet.has(posKey(agent.position))) return;
        const color = getAgentColor(agent.agent_id, idx);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.lineDashOffset = -(ts * 0.025);
        ctx.beginPath();
        ctx.moveTo((agent.position.col + 0.5) * tileSize, (agent.position.row + 0.5) * tileSize);
        for (const step of agent.planned_path) {
          ctx.lineTo((step.col + 0.5) * tileSize, (step.row + 0.5) * tileSize);
        }
        ctx.stroke();

        const dest = agent.planned_path[agent.planned_path.length - 1];
        const dx = (dest.col + 0.5) * tileSize;
        const dy = (dest.row + 0.5) * tileSize;
        ctx.setLineDash([]);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(dx, dy, Math.max(3, tileSize * 0.16), 0, Math.PI * 2);
        ctx.moveTo(dx - 5, dy);
        ctx.lineTo(dx + 5, dy);
        ctx.moveTo(dx, dy - 5);
        ctx.lineTo(dx, dy + 5);
        ctx.stroke();
        ctx.restore();
      });

      for (const ghost of tick.ghosts || []) {
        if (!Array.isArray(ghost.bribe_path) || ghost.bribe_path.length === 0) continue;
        ctx.save();
        ctx.strokeStyle = pal.bribeStroke;
        ctx.lineWidth = 2.2;
        ctx.setLineDash([3, 3]);
        ctx.lineDashOffset = -(ts * 0.02);
        ctx.beginPath();
        ctx.moveTo((ghost.position.col + 0.5) * tileSize, (ghost.position.row + 0.5) * tileSize);
        for (const step of ghost.bribe_path) {
          ctx.lineTo((step.col + 0.5) * tileSize, (step.row + 0.5) * tileSize);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Layer 7: Geometric Ghost Sprites (Domed Silhouette + 3-Tooth Chevron Hem + Bribed Badge)
      for (const ghost of tick.ghosts || []) {
        if (fogSet && !fogSet.has(posKey(ghost.position))) continue;
        const cx = (ghost.position.col + 0.5) * tileSize;
        const cy = (ghost.position.row + 0.5) * tileSize;
        const r = tileSize * 0.34;
        const isBribed = ghost.mode === "BRIBED";
        const isScared = !isBribed && (Boolean(ghost.frightened) || ghost.mode === "SCARED");

        if (isBribed) {
          ctx.save();
          ctx.strokeStyle = pal.bribeStroke;
          ctx.lineWidth = 1.8;
          ctx.setLineDash([3, 2]);
          ctx.beginPath();
          ctx.arc(cx, cy, r + 3.2, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }

        const bodyColor = isBribed
          ? pal.bribeFill
          : (isScared ? (Math.floor(ts / 220) % 2 === 0 ? pal.scaredA : pal.scaredB) : pal.chaseGhost);
        ctx.fillStyle = bodyColor;
        ctx.beginPath();
        ctx.arc(cx, cy - r * 0.08, r, Math.PI, 0);
        ctx.lineTo(cx + r, cy + r);
        ctx.lineTo(cx + r * 0.66, cy + r * 0.68);
        ctx.lineTo(cx + r * 0.33, cy + r);
        ctx.lineTo(cx, cy + r * 0.68);
        ctx.lineTo(cx - r * 0.33, cy + r);
        ctx.lineTo(cx - r * 0.66, cy + r * 0.68);
        ctx.lineTo(cx - r, cy + r);
        ctx.closePath();
        ctx.fill();
        ctx.strokeStyle = pal.ghostStroke;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        if (isBribed) {
          const br = Math.max(4.5, r * 0.48);
          const bx = cx;
          const by = cy + r * 0.05;
          ctx.fillStyle = pal.pillBg;
          ctx.beginPath();
          ctx.arc(bx, by, br, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = pal.ghostStroke;
          ctx.lineWidth = 1.2;
          ctx.stroke();
          ctx.fillStyle = pal.pillText;
          ctx.font = `700 ${Math.max(8, Math.round(br * 1.45))}px 'JetBrains Mono', ui-monospace, monospace`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("$", bx, by + 0.5);
          ctx.textAlign = "start";
          ctx.textBaseline = "alphabetic";
        } else if (isScared) {
          ctx.fillStyle = pal.ghostEyeWhite;
          const er = Math.max(1.4, r * 0.16);
          ctx.beginPath();
          ctx.arc(cx - r * 0.3, cy - r * 0.2, er, 0, Math.PI * 2);
          ctx.arc(cx + r * 0.3, cy - r * 0.2, er, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = pal.ghostEyeWhite;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(cx - r * 0.52, cy + r * 0.26);
          ctx.lineTo(cx - r * 0.26, cy + r * 0.08);
          ctx.lineTo(cx, cy + r * 0.26);
          ctx.lineTo(cx + r * 0.26, cy + r * 0.08);
          ctx.lineTo(cx + r * 0.52, cy + r * 0.26);
          ctx.stroke();
        } else {
          ctx.fillStyle = pal.ghostEyeWhite;
          const er = Math.max(1.8, r * 0.24);
          ctx.beginPath();
          ctx.arc(cx - r * 0.34, cy - r * 0.15, er, 0, Math.PI * 2);
          ctx.arc(cx + r * 0.34, cy - r * 0.15, er, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = pal.ghostPupil;
          ctx.beginPath();
          ctx.arc(cx - r * 0.32, cy - r * 0.15, er * 0.5, 0, Math.PI * 2);
          ctx.arc(cx + r * 0.36, cy - r * 0.15, er * 0.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Layer 8: Directional Pacman sprites + sight-cone ticks + crisp status rings + label pill
      const dirAngle = { EAST: 0, SOUTH: Math.PI / 2, WEST: Math.PI, NORTH: -Math.PI / 2 };
      (tick.agents || []).forEach((agent, idx) => {
        if (!agent.alive) return;
        if (fogSet && agent.agent_id !== focusId && !fogSet.has(posKey(agent.position))) return;
        const cx = (agent.position.col + 0.5) * tileSize;
        const cy = (agent.position.row + 0.5) * tileSize;
        const r = tileSize * 0.35;
        const color = getAgentColor(agent.agent_id, idx);

        if (agent.sonar_turns > 0) {
          ctx.save();
          ctx.strokeStyle = pal.sonarRing;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(cx, cy, r + 5.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
        if (agent.grace_shield_turns > 0) {
          ctx.save();
          ctx.strokeStyle = pal.shieldRing;
          ctx.lineWidth = 1.8;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.arc(cx, cy, r + 3.5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
        if (agent.power_pellet_turns > 0) {
          ctx.save();
          ctx.strokeStyle = pal.powerRing;
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.arc(cx, cy, r + 2, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
        if (agent.emp_turns > 0) {
          ctx.save();
          ctx.strokeStyle = pal.empRing;
          ctx.lineWidth = 2;
          const phase = ts * 0.008;
          ctx.beginPath();
          ctx.arc(cx, cy, r + 4.5, phase, phase + 1.2);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(cx, cy, r + 4.5, phase + Math.PI, phase + Math.PI + 1.2);
          ctx.stroke();
          ctx.restore();
        }

        const facing = state.lastFacing[agent.agent_id] || "EAST";
        const rot = Object.prototype.hasOwnProperty.call(dirAngle, facing) ? dirAngle[facing] : 0;
        const mouth = 0.14 + 0.24 * Math.abs(Math.sin(ts * 0.012 + idx));

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(cx, cy, r, rot + mouth, rot + Math.PI * 2 - mouth);
        ctx.lineTo(cx, cy);
        ctx.closePath();
        ctx.fill();
        ctx.strokeStyle = pal.pacStroke;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // 3 radial directional sight-cone tick marks ahead of rot
        ctx.save();
        ctx.strokeStyle = pal.sightTickColor || color;
        ctx.lineWidth = 1.4;
        for (const offset of [-0.28, 0, 0.28]) {
          const ang = rot + offset;
          ctx.beginPath();
          ctx.moveTo(cx + Math.cos(ang) * (r + 2), cy + Math.sin(ang) * (r + 2));
          ctx.lineTo(cx + Math.cos(ang) * (r + 5.5), cy + Math.sin(ang) * (r + 5.5));
          ctx.stroke();
        }
        ctx.restore();

        const lbl = String(agent.agent_id);
        ctx.font = "600 9px 'JetBrains Mono', ui-monospace, monospace";
        const tw = ctx.measureText(lbl).width + 6;
        const lx = Math.max(2, Math.min(targetW - tw - 2, cx - tw / 2));
        const ly = Math.max(2, cy - r - 15);
        ctx.fillStyle = pal.pillBg;
        ctx.fillRect(lx, ly, tw, 12);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.strokeRect(lx, ly, tw, 12);
        ctx.fillStyle = pal.pillText;
        ctx.fillText(lbl, lx + 3, ly + 9);
      });
    }

    function applyTreeViewBox(svg) {
      const tv = state.treeView;
      const minW = Math.min(320, tv.worldW);
      const maxW = tv.worldW * 2.5;
      const minH = tv.worldH * (minW / Math.max(1, tv.worldW));
      const maxH = tv.worldH * 2.5;
      tv.vw = Math.max(minW, Math.min(maxW, Number(tv.vw) || tv.worldW));
      tv.vh = Math.max(minH, Math.min(maxH, Number(tv.vh) || tv.worldH));
      if (!Number.isFinite(tv.vx)) tv.vx = 0;
      if (!Number.isFinite(tv.vy)) tv.vy = 0;
      svg.setAttribute("viewBox", `${tv.vx.toFixed(2)} ${tv.vy.toFixed(2)} ${tv.vw.toFixed(2)} ${tv.vh.toFixed(2)}`);
      const zoomPct = Math.round((tv.worldW / Math.max(1, tv.vw)) * 100);
      const zoomEl = document.getElementById("tree-zoom-label");
      if (zoomEl) zoomEl.textContent = `${zoomPct}%`;
    }

    function fitFullTree() {
      const tv = state.treeView;
      tv.vx = 0;
      tv.vy = 0;
      tv.vw = tv.worldW;
      tv.vh = tv.worldH;
      tv.userAdjusted = false;
    }

    function focusActiveTreePath(nodesById, activeNodes) {
      const tv = state.treeView;
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      let count = 0;
      for (const nid of activeNodes) {
        const node = nodesById.get(nid);
        if (!node) continue;
        count += 1;
        minX = Math.min(minX, node.px);
        maxX = Math.max(maxX, node.px);
        minY = Math.min(minY, node.py);
        maxY = Math.max(maxY, node.py);
      }
      if (count === 0) return;

      const padX = 180;
      const padY = 95;
      const minW = Math.min(tv.worldW, 680);
      const minH = Math.min(tv.worldH, 280);
      let boxW = Math.max(minW, (maxX - minX) + 2 * padX);
      let boxH = Math.max(minH, (maxY - minY) + 2 * padY);

      const vp = document.getElementById("tree-viewport");
      const vpRect = vp ? vp.getBoundingClientRect() : null;
      const targetAspect = (vpRect && vpRect.width > 0 && vpRect.height > 0)
        ? (vpRect.width / vpRect.height)
        : (tv.worldW / Math.max(1, tv.worldH));

      if (boxW / Math.max(1, boxH) < targetAspect) {
        boxW = boxH * targetAspect;
      } else {
        boxH = boxW / targetAspect;
      }

      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      tv.vw = Math.min(tv.worldW * 2.5, boxW);
      tv.vh = Math.min(tv.worldH * 2.5, boxH);
      tv.vx = cx - tv.vw / 2;
      tv.vy = cy - tv.vh / 2;
    }

    function resolveSelectedTreeAndAgent(tick) {
      const treeSelVal = document.getElementById("sel-tree-agent").value;
      const agents = (tick && Array.isArray(tick.agents)) ? tick.agents : [];
      let selectedAgent = null;
      let tree = null;

      if (treeSelVal && treeSelVal.startsWith("tree:")) {
        const key = treeSelVal.slice(5);
        tree = state.trees[key] || null;
        selectedAgent = agents.find(a => a.profile === key || a.agent_id === key) || null;
      } else {
        selectedAgent = agents.find(a => a.agent_id === treeSelVal)
          || agents.find(a => a.id3_trace)
          || agents[0]
          || null;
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
      return { tree, selectedAgent };
    }

    function renderId3Breadcrumb(tick) {
      const bar = document.getElementById("id3-breadcrumb");
      if (!bar) return;
      const { selectedAgent } = resolveSelectedTreeAndAgent(tick);
      const trace = selectedAgent && selectedAgent.id3_trace ? selectedAgent.id3_trace : null;
      if (!trace) {
        bar.replaceChildren(makeEl("span", "No active ID3 rule path.", "muted"));
        return;
      }
      const nodes = [];
      const agentIdx = (tick && Array.isArray(tick.agents))
        ? Math.max(0, tick.agents.findIndex(a => a.agent_id === selectedAgent.agent_id))
        : 0;
      const aBadge = makeEl("span", selectedAgent.agent_id, "crumb-chip");
      aBadge.style.borderColor = getAgentColor(selectedAgent.agent_id, agentIdx);
      aBadge.style.color = getAgentTextColor(selectedAgent.agent_id, agentIdx);
      nodes.push(aBadge);

      const steps = Array.isArray(trace.steps) ? trace.steps : [];
      steps.forEach((s) => {
        const chip = makeEl("span", `${String(s.attribute)}: ${String(s.branch_taken)}`, "crumb-chip");
        chip.setAttribute(
          "title",
          `Node #${s.node_id} | obs=${s.observed_value} | H=${Number(s.entropy || 0).toFixed(3)} | IG=${Number(s.info_gain || 0).toFixed(3)} | n=${s.samples}`
        );
        nodes.push(makeEl("span", "->", "muted"));
        nodes.push(chip);
      });

      const confPct = `${Math.round(Number(trace.confidence || 0) * 100)}%`;
      const predChip = makeEl("span", `${String(trace.predicted_class || "")} (${confPct})`, "crumb-chip is-pred");
      nodes.push(makeEl("span", "->", "muted"));
      nodes.push(predChip);
      bar.replaceChildren(...nodes);
    }

    function renderTreeSVG(tick) {
      const svg = document.getElementById("id3-tree-svg");
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      const pal = getCanvasPalette();

      const { tree, selectedAgent } = resolveSelectedTreeAndAgent(tick);
      const ns = "http://www.w3.org/2000/svg";
      if (!tree || !Array.isArray(tree.nodes) || tree.nodes.length === 0) {
        fitFullTree();
        applyTreeViewBox(svg);
        const msg = document.createElementNS(ns, "text");
        msg.setAttribute("x", "20");
        msg.setAttribute("y", "36");
        msg.setAttribute("fill", pal.treeBgText);
        msg.setAttribute("font-size", "13");
        msg.setAttribute("font-family", "'JetBrains Mono', ui-monospace, monospace");
        msg.textContent = "No TreeVisualPayload loaded yet (call set_tree_topologies).";
        svg.appendChild(msg);
        return;
      }

      let activeNodes = new Set();
      let activeEdges = new Set();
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
      } else {
        activeNodes = new Set(tree.active_node_ids || []);
        activeEdges = new Set(tree.active_edge_keys || []);
        for (const n of tree.nodes) {
          if (n.active) activeNodes.add(n.node_id);
        }
        for (const e of tree.edges || []) {
          if (e.active) activeEdges.add(e.edge_key || `${e.source_id}->${e.target_id}`);
        }
      }

      const leafCount = Math.max(1, tree.nodes.filter(n => n.is_leaf).length);
      const maxDepth = Math.max(1, ...tree.nodes.map(n => Number(n.depth || 0)));
      const W = Math.max(900, leafCount * 140);
      const H = Math.max(360, (maxDepth + 1) * 110);
      svg.dataset.canvasWidth = String(W);
      svg.dataset.canvasHeight = String(H);

      const treeKey = `${tree.tree_id || ""}:${tree.node_count || tree.nodes.length}:${leafCount}:${maxDepth}`;
      const tv = state.treeView;
      if (treeKey !== tv.treeKey || tv.worldW !== W || tv.worldH !== H) {
        tv.worldW = W;
        tv.worldH = H;
        tv.treeKey = treeKey;
        if (!tv.userAdjusted) {
          tv.vx = 0;
          tv.vy = 0;
          tv.vw = W;
          tv.vh = H;
        }
      }

      const nodesById = new Map();
      const hasCoords = tree.nodes.some(n => Number(n.x) !== 0 || Number(n.y) !== 0);
      const padX = 82;
      const padY = 50;

      if (hasCoords) {
        const xs = tree.nodes.map(n => Number(n.x || 0));
        const ys = tree.nodes.map(n => Number(n.y || 0));
        const minX = Math.min(...xs), maxX = Math.max(...xs);
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        const rawSpanX = maxX - minX;
        const rawSpanY = maxY - minY;
        for (const n of tree.nodes) {
          const px = rawSpanX > 1e-6 ? padX + ((Number(n.x) - minX) / rawSpanX) * (W - 2 * padX) : W / 2;
          const py = rawSpanY > 1e-6 ? padY + ((Number(n.y) - minY) / rawSpanY) * (H - 2 * padY) : H / 2;
          nodesById.set(n.node_id, { ...n, px, py });
        }
      } else {
        // Bottom-up contour leaf-slot layout preventing branch crossings
        const rawById = new Map(tree.nodes.map(n => [n.node_id, n]));
        const childrenBySrc = new Map();
        for (const e of tree.edges || []) {
          if (!childrenBySrc.has(e.source_id)) childrenBySrc.set(e.source_id, []);
          childrenBySrc.get(e.source_id).push(e.target_id);
        }
        const slots = new Map();
        let nextSlot = 0;
        const visited = new Set();
        function assignSlot(nid) {
          if (visited.has(nid)) return slots.get(nid) ?? 0;
          visited.add(nid);
          const kids = (childrenBySrc.get(nid) || []).filter(cid => rawById.has(cid));
          if (kids.length === 0) {
            const s = nextSlot++;
            slots.set(nid, s);
            return s;
          }
          const childSlots = kids.map(assignSlot);
          const mid = (childSlots[0] + childSlots[childSlots.length - 1]) / 2;
          slots.set(nid, mid);
          return mid;
        }
        const rootId = tree.root_id ?? tree.nodes[0].node_id;
        if (rawById.has(rootId)) assignSlot(rootId);
        for (const n of tree.nodes) {
          if (!visited.has(n.node_id)) assignSlot(n.node_id);
        }
        const maxSlot = Math.max(1, nextSlot - 1);
        for (const n of tree.nodes) {
          const s = slots.get(n.node_id) ?? 0;
          const px = nextSlot <= 1 ? W / 2 : padX + (s / maxSlot) * (W - 2 * padX);
          const py = padY + (Number(n.depth || 0) / maxDepth) * (H - 2 * padY);
          nodesById.set(n.node_id, { ...n, px, py });
        }
      }

      const boxW = 128;
      const boxH = 44;
      const edgesBySource = new Map();
      for (const e of tree.edges || []) {
        if (!edgesBySource.has(e.source_id)) edgesBySource.set(e.source_id, []);
        edgesBySource.get(e.source_id).push(e);
      }

      const inactiveEdgeGroup = document.createElementNS(ns, "g");
      const activeEdgeGroup = document.createElementNS(ns, "g");
      svg.appendChild(inactiveEdgeGroup);
      svg.appendChild(activeEdgeGroup);

      for (const group of edgesBySource.values()) {
        const fanCount = group.length;
        group.forEach((e, sibIdx) => {
          const src = nodesById.get(e.source_id);
          const dst = nodesById.get(e.target_id);
          if (!src || !dst) return;
          const key = e.edge_key || `${e.source_id}->${e.target_id}`;
          const isActive = activeEdges.has(key);
          const targetLayer = isActive ? activeEdgeGroup : inactiveEdgeGroup;

          const x0 = src.px;
          const y0 = src.py + boxH / 2;
          const x3 = dst.px;
          const y3 = dst.py - boxH / 2;
          const stagger = fanCount >= 3 ? (sibIdx % 2 === 0 ? -7 : 7) : 0;
          const midY = (y0 + y3) * 0.5 + stagger;
          const dx = x3 - x0;
          let dPath;
          if (Math.abs(dx) < 2) {
            dPath = `M ${x0.toFixed(1)} ${y0.toFixed(1)} L ${x3.toFixed(1)} ${y3.toFixed(1)}`;
          } else {
            const ch = Math.min(8, Math.abs(dx) * 0.32, Math.abs(midY - y0) * 0.45, Math.abs(y3 - midY) * 0.45);
            const sx = dx > 0 ? 1 : -1;
            dPath = `M ${x0.toFixed(1)} ${y0.toFixed(1)} L ${x0.toFixed(1)} ${(midY - ch).toFixed(1)} L ${(x0 + sx * ch).toFixed(1)} ${midY.toFixed(1)} L ${(x3 - sx * ch).toFixed(1)} ${midY.toFixed(1)} L ${x3.toFixed(1)} ${(midY + ch).toFixed(1)} L ${x3.toFixed(1)} ${y3.toFixed(1)}`;
          }

          const path = document.createElementNS(ns, "path");
          path.setAttribute("d", dPath);
          path.setAttribute("fill", "none");
          path.setAttribute("stroke", isActive ? pal.treeEdgeActive : pal.treeEdgeIdle);
          path.setAttribute("stroke-width", isActive ? "2.5" : "1.5");
          path.setAttribute("stroke-linejoin", "round");
          if (isActive) path.setAttribute("class", "tree-active-glow");
          targetLayer.appendChild(path);

          if (isActive) {
            for (const [ax, ay] of [[x0, y0], [x3, y3]]) {
              const dot = document.createElementNS(ns, "circle");
              dot.setAttribute("cx", ax.toFixed(1));
              dot.setAttribute("cy", ay.toFixed(1));
              dot.setAttribute("r", "2.8");
              dot.setAttribute("fill", pal.treeEdgeActive);
              targetLayer.appendChild(dot);
            }
          }

          const rawLbl = String(e.branch_label || "").trim();
          if (rawLbl.length > 0) {
            const lblText = rawLbl.length > 14 ? `${rawLbl.slice(0, 13)}…` : rawLbl;
            const pillX = x3;
            const pillY = Math.min(y3 - 11, midY + (y3 - midY) * 0.52);
            const pillW = Math.max(38, Math.min(96, lblText.length * 6.3 + 12));
            const pillH = 15;

            const pillRect = document.createElementNS(ns, "rect");
            pillRect.setAttribute("x", (pillX - pillW / 2).toFixed(1));
            pillRect.setAttribute("y", (pillY - pillH / 2).toFixed(1));
            pillRect.setAttribute("width", pillW.toFixed(1));
            pillRect.setAttribute("height", String(pillH));
            pillRect.setAttribute("rx", "3");
            pillRect.setAttribute("fill", pal.treePillBg);
            pillRect.setAttribute("stroke", isActive ? pal.treeEdgeActive : pal.treeEdgeIdle);
            pillRect.setAttribute("stroke-width", isActive ? "1.4" : "1");
            targetLayer.appendChild(pillRect);

            const lbl = document.createElementNS(ns, "text");
            lbl.setAttribute("x", pillX.toFixed(1));
            lbl.setAttribute("y", (pillY + 3).toFixed(1));
            lbl.setAttribute("text-anchor", "middle");
            lbl.setAttribute("fill", isActive ? pal.treePillTextActive : pal.treePillTextIdle);
            lbl.setAttribute("font-size", "9");
            lbl.setAttribute("font-weight", isActive ? "700" : "500");
            lbl.setAttribute("font-family", "'JetBrains Mono', ui-monospace, monospace");
            lbl.textContent = lblText;
            targetLayer.appendChild(lbl);
          }
        });
      }

      for (const n of nodesById.values()) {
        const isActive = activeNodes.has(n.node_id);
        const g = document.createElementNS(ns, "g");
        if (isActive) g.setAttribute("class", "tree-active-glow");
        const nx = n.px - boxW / 2;
        const ny = n.py - boxH / 2;

        if (n.is_leaf) {
          const rect = document.createElementNS(ns, "rect");
          rect.setAttribute("x", String(nx));
          rect.setAttribute("y", String(ny));
          rect.setAttribute("width", String(boxW));
          rect.setAttribute("height", String(boxH));
          rect.setAttribute("rx", "3");
          rect.setAttribute("fill", isActive ? pal.treeLeafActiveBg : pal.treeCardBg);
          rect.setAttribute("stroke", isActive ? pal.treeLeafActiveBg : pal.treeInk);
          rect.setAttribute("stroke-width", isActive ? "2" : "1.4");
          g.appendChild(rect);

          const rawLine1 = String(n.prediction || n.majority_class || "LEAF");
          const predCount = (n.class_counts && Object.prototype.hasOwnProperty.call(n.class_counts, rawLine1))
            ? n.class_counts[rawLine1]
            : "";
          const line2 = predCount !== "" && predCount !== null && predCount !== undefined
            ? `(${predCount}/${n.samples})`
            : `(n=${n.samples})`;
          const line1 = rawLine1.length > 18 ? `${rawLine1.slice(0, 17)}…` : rawLine1;

          const txt1 = document.createElementNS(ns, "text");
          txt1.setAttribute("x", String(n.px));
          txt1.setAttribute("y", String(n.py - 3));
          txt1.setAttribute("text-anchor", "middle");
          txt1.setAttribute("fill", isActive ? pal.treeLeafActiveFg : pal.treeInk);
          txt1.setAttribute("font-size", "10");
          txt1.setAttribute("font-weight", "700");
          txt1.setAttribute("font-family", "'JetBrains Mono', ui-monospace, monospace");
          txt1.textContent = line1;
          g.appendChild(txt1);

          const txt2 = document.createElementNS(ns, "text");
          txt2.setAttribute("x", String(n.px));
          txt2.setAttribute("y", String(n.py + 12));
          txt2.setAttribute("text-anchor", "middle");
          txt2.setAttribute("fill", isActive ? pal.treeLeafActiveFg : pal.treeMuted);
          txt2.setAttribute("font-size", "9");
          txt2.setAttribute("font-family", "'JetBrains Mono', ui-monospace, monospace");
          txt2.textContent = line2;
          g.appendChild(txt2);

          const title = document.createElementNS(ns, "title");
          title.textContent = `Node #${n.node_id} | ${rawLine1} | samples=${n.samples} | H=${Number(n.entropy || 0).toFixed(3)} | IG=${Number(n.info_gain || 0).toFixed(3)}`;
          g.appendChild(title);
        } else {
          const rect = document.createElementNS(ns, "rect");
          rect.setAttribute("x", String(nx));
          rect.setAttribute("y", String(ny));
          rect.setAttribute("width", String(boxW));
          rect.setAttribute("height", String(boxH));
          rect.setAttribute("rx", "2");
          rect.setAttribute("fill", isActive ? pal.treeCardBg : pal.treeCardAlt);
          rect.setAttribute("stroke", isActive ? pal.treeEdgeActive : pal.treeInk);
          rect.setAttribute("stroke-width", isActive ? "2" : "1.4");
          g.appendChild(rect);

          const hdrBand = document.createElementNS(ns, "rect");
          hdrBand.setAttribute("x", String(nx));
          hdrBand.setAttribute("y", String(ny));
          hdrBand.setAttribute("width", String(boxW));
          hdrBand.setAttribute("height", "18");
          hdrBand.setAttribute("rx", "1");
          hdrBand.setAttribute("fill", isActive ? pal.treeHeaderActive : pal.treeHeaderIdle);
          g.appendChild(hdrBand);

          const rawLine1 = String(n.split_attribute || `#${n.node_id}`);
          const line1 = rawLine1.length > 18 ? `${rawLine1.slice(0, 17)}…` : rawLine1;
          const line2 = `n=${n.samples} | H=${Number(n.entropy || 0).toFixed(2)}`;

          const txt1 = document.createElementNS(ns, "text");
          txt1.setAttribute("x", String(n.px));
          txt1.setAttribute("y", String(ny + 12.5));
          txt1.setAttribute("text-anchor", "middle");
          txt1.setAttribute("fill", isActive ? (pal.treeHeaderActiveFg || pal.treeHeaderFg) : pal.treeHeaderFg);
          txt1.setAttribute("font-size", "9.5");
          txt1.setAttribute("font-weight", "700");
          txt1.setAttribute("font-family", "'JetBrains Mono', ui-monospace, monospace");
          txt1.textContent = line1;
          g.appendChild(txt1);

          const txt2 = document.createElementNS(ns, "text");
          txt2.setAttribute("x", String(n.px));
          txt2.setAttribute("y", String(ny + 33));
          txt2.setAttribute("text-anchor", "middle");
          txt2.setAttribute("fill", isActive ? pal.treeInk : pal.treeMuted);
          txt2.setAttribute("font-size", "9");
          txt2.setAttribute("font-family", "'JetBrains Mono', ui-monospace, monospace");
          txt2.textContent = line2;
          g.appendChild(txt2);

          const title = document.createElementNS(ns, "title");
          title.textContent = `Node #${n.node_id} | ${rawLine1} | samples=${n.samples} | H=${Number(n.entropy || 0).toFixed(3)} | IG=${Number(n.info_gain || 0).toFixed(3)}`;
          g.appendChild(title);
        }
        svg.appendChild(g);
      }

      if (state.treeView.focusActive && activeNodes.size > 0) {
        focusActiveTreePath(nodesById, activeNodes);
      }
      applyTreeViewBox(svg);
    }

    function renderLeaderboard(tick) {
      const listEl = document.getElementById("agents-list");
      const countBadge = document.getElementById("agent-count-badge");
      const agents = Array.isArray(tick.agents) ? tick.agents : [];
      countBadge.textContent = String(agents.length);
      if (agents.length === 0) {
        listEl.replaceChildren(makeEl("div", "Waiting for telemetry ticks...", "muted"));
        return;
      }

      const maxLives = Math.min(20, Math.max(0, Math.floor(Number(state.config && state.config.initial_lives ? state.config.initial_lives : 3) || 3)));
      const bribedByGhost = new Set((tick.ghosts || []).filter(g => g.mode === "BRIBED").map(g => g.bribed_target_id));
      const ranked = agents.map((a, idx) => ({ agent: a, idx, score: computeOfficialScore(a) }))
        .sort((x, y) => y.score - x.score);
      const activeInspectId = (state.inspectedAgentId && !String(state.inspectedAgentId).startsWith("tree:"))
        ? state.inspectedAgentId
        : state.controls.focus_agent_id;

      const cards = ranked.map(({ agent: a, idx, score }, rankIdx) => {
        const color = getAgentColor(a.agent_id, idx);
        const textColor = getAgentTextColor(a.agent_id, idx);
        const isFocused = activeInspectId === a.agent_id;
        const card = makeEl("div", null, "agent-card");
        card.style.borderLeftColor = color;
        card.style.setProperty("--agent-sig", color);
        card.style.setProperty("--agent-sig-text", textColor);
        if (!a.alive) card.classList.add("is-dead");
        if (isFocused) {
          card.classList.add("is-focused");
        }

        const r1 = makeEl("div", null, "agent-row");
        const idWrap = makeEl("div", null, "agent-id-wrap");
        idWrap.appendChild(makeEl("span", `#${rankIdx + 1}`, "rank-tag"));
        const dot = makeEl("span", null, "color-dot");
        dot.style.background = color;
        idWrap.appendChild(dot);
        idWrap.appendChild(makeEl("span", a.agent_id, "agent-name"));
        if (state.humanAgents.includes(a.agent_id)) {
          const hb = makeEl("span", "HUMAN", "badge");
          hb.style.borderColor = "var(--p3)";
          hb.style.color = "var(--p3)";
          idWrap.appendChild(hb);
        }
        if (!a.alive) idWrap.appendChild(makeEl("span", "DEAD", "badge"));
        r1.appendChild(idWrap);
        r1.appendChild(makeEl("span", score.toFixed(1), "score-pill"));
        card.appendChild(r1);

        const r2 = makeEl("div", null, "agent-row");
        const prof = makeEl("span", a.profile, "badge");
        prof.style.color = textColor;
        r2.appendChild(prof);
        r2.appendChild(makeEl("span", `$${Number(a.wallet).toFixed(1)}`, "num"));
        const hearts = makeEl("span", null, "hearts");
        const aliveLives = Math.min(20, Math.max(0, Math.floor(Number(a.lives) || 0)));
        const totalSlots = Math.max(maxLives, aliveLives);
        hearts.appendChild(document.createTextNode("♥".repeat(aliveLives)));
        if (totalSlots > aliveLives) {
          hearts.appendChild(makeEl("span", "♡".repeat(totalSlots - aliveLives), "lost"));
        }
        r2.appendChild(hearts);
        card.appendChild(r2);

        const effRow = makeEl("div", null, "effect-row");
        if (a.power_pellet_turns > 0) effRow.appendChild(makeEl("span", `POWER ${a.power_pellet_turns}t`, "effect-pill effect-power"));
        if (a.sonar_turns > 0) effRow.appendChild(makeEl("span", `SONAR ${a.sonar_turns}t`, "effect-pill effect-sonar"));
        if (a.emp_turns > 0) effRow.appendChild(makeEl("span", `EMP ${a.emp_turns}t`, "effect-pill effect-emp"));
        if (a.grace_shield_turns > 0) effRow.appendChild(makeEl("span", `SHIELD ${a.grace_shield_turns}t`, "effect-pill effect-shield"));
        if (bribedByGhost.has(a.agent_id)) effRow.appendChild(makeEl("span", "BRIBE", "effect-pill effect-bribe"));
        if (effRow.childNodes.length > 0) card.appendChild(effRow);

        const r4 = makeEl("div", null, "agent-row");
        r4.appendChild(makeEl("span", a.decision_class, "badge"));
        const inspectBtn = makeEl("button", isFocused ? "Inspecting" : "Inspect Agent", isFocused ? "btn-inspect is-active" : "btn-inspect");
        inspectBtn.type = "button";
        inspectBtn.setAttribute("data-inspect-agent", a.agent_id);
        r4.appendChild(inspectBtn);
        card.appendChild(r4);

        return card;
      });
      listEl.replaceChildren(...cards);
    }

    function updateSpaceActionButton(tick) {
      const btn = document.getElementById("btn-space-action");
      if (!btn) return;
      btn.classList.remove("is-ready", "is-blocked");
      btn.disabled = false;
      const ob = tick && tick.auction_order_book ? tick.auction_order_book : null;
      if (!ob || ob.status !== "OPEN") {
        btn.textContent = "[Space] NO OPEN AUCTION";
        btn.disabled = true;
        return;
      }
      const humanId = (document.getElementById("human-agent-id").value || "pacman_0").trim() || "pacman_0";
      const agent = (tick.agents || []).find(a => a.agent_id === humanId) || null;
      const isDutch = ob.auction_type === "DUTCH";
      const price = Number(ob.current_price || 0);
      const reserve = Number(ob.reserve_price || 0);
      const rawStr = String(document.getElementById("human-bid-amount").value || "").trim();
      const rawBid = rawStr === "" ? NaN : Number(rawStr);
      const targetAmt = isDutch ? price : rawBid;
      const itemLabel = String(ob.item_type || "");

      if (!isDutch && (rawBid < 0 || !Number.isFinite(rawBid))) {
        btn.classList.add("is-blocked");
        btn.disabled = true;
        btn.textContent = `[Space] INVALID BID • ${itemLabel}`;
        return;
      }
      if (!agent || !agent.alive || !Number.isFinite(Number(agent.wallet))) {
        btn.classList.add("is-blocked");
        btn.disabled = true;
        btn.textContent = `[Space] ${agent && !agent.alive ? "DEAD" : "NO AGENT"} • ${itemLabel}`;
        return;
      }

      const wallet = Number(agent.wallet);
      const amtText = Number.isInteger(targetAmt) ? String(targetAmt) : targetAmt.toFixed(1);
      let suffix = "";
      if (wallet < targetAmt) {
        suffix = ` • SHORT $${(targetAmt - wallet).toFixed(1)}`;
        btn.classList.add("is-blocked");
      } else if (!isDutch && targetAmt < reserve) {
        suffix = " • BELOW RES";
        btn.classList.add("is-blocked");
      } else {
        btn.classList.add("is-ready");
      }
      const actionLabel = isDutch ? `SNIPE $${amtText}` : `BID $${amtText}`;
      btn.textContent = `[Space] ${actionLabel} • ${itemLabel}${suffix}`;
    }

    function renderEventTicker() {
      const ticker = document.getElementById("event-ticker");
      if (!ticker) return;
      if (state.eventBuffer.length === 0) {
        ticker.replaceChildren(makeEl("div", "Waiting for arena events...", "muted"));
        return;
      }
      const rows = state.eventBuffer.map((ev) => {
        const div = makeEl("div", null, "event-row");
        if (ev.event_type === "AUCTION_OPENED" || ev.event_type === "AUCTION_CLEARED" || ev.event_type === "ITEM_APPLIED") {
          div.classList.add("ev-auction");
        } else if (ev.event_type === "GHOST_EATEN") {
          div.classList.add("ev-ghost");
        } else if (ev.event_type === "AGENT_DIED" || ev.event_type === "AGENT_RESPAWNED") {
          div.classList.add("ev-death");
        } else if (ev.event_type === "LIQUIDITY_TAX_APPLIED") {
          div.classList.add("ev-tax");
        }
        const detail = ev.message ? ev.message : `${ev.agent_id ? ev.agent_id + " " : ""}${ev.event_type}`;
        div.textContent = `T${ev.turn} [${ev.event_type}] ${detail}`;
        return div;
      });
      ticker.replaceChildren(...rows);
    }

    function renderPanels() {
      const tick = state.tick;
      const seedVal = (state.summary && state.summary.seed !== undefined)
        ? state.summary.seed
        : (state.replayMeta && state.replayMeta.summary && state.replayMeta.summary.seed !== undefined
          ? state.replayMeta.summary.seed
          : "-");
      document.getElementById("meta-seed").textContent = String(seedVal);

      if (!tick) {
        renderEventTicker();
        return;
      }

      const maxTurns = state.config && state.config.max_turns ? state.config.max_turns : 300;
      document.getElementById("meta-match").textContent = tick.match_id || "-";
      document.getElementById("meta-turn").textContent = `${tick.turn ?? 0} / ${maxTurns}`;
      document.getElementById("meta-supply").textContent = Number(tick.total_money_supply ?? 0).toFixed(2);
      document.getElementById("meta-coins").textContent = String(tick.remaining_coins ?? 0);

      renderLeaderboard(tick);
      updateSpaceActionButton(tick);

      const obEl = document.getElementById("order-book");
      const mechBadge = document.getElementById("auction-mech-badge");
      const progFill = document.getElementById("auction-progress-fill");
      const ob = tick.auction_order_book;

      if (!ob) {
        mechBadge.textContent = "IDLE";
        mechBadge.style.color = "var(--muted)";
        mechBadge.style.background = "";
        mechBadge.style.borderColor = "";
        progFill.style.width = "0%";
        obEl.replaceChildren(makeEl("span", "No active auction on this tick.", "muted"));
      } else {
        const isDutch = ob.auction_type === "DUTCH";
        mechBadge.textContent = isDutch ? "DUTCH DESCENDING CLOCK" : "VICKREY SEALED-BID";
        if (ob.status === "OPEN") {
          mechBadge.style.background = "var(--badge-auction-bg)";
          mechBadge.style.color = "var(--badge-auction-fg)";
          mechBadge.style.borderColor = "var(--badge-auction-bg)";
        } else {
          mechBadge.style.background = "";
          mechBadge.style.borderColor = "";
          mechBadge.style.color = "var(--text)";
        }

        if (ob.status !== "OPEN") {
          progFill.style.width = "100%";
        } else if (state.auctionTracker) {
          const elapsed = Math.max(1, Number(tick.turn || 0) - state.auctionTracker.startTurn + 1);
          const pct = Math.min(100, Math.max(10, Math.round((elapsed / state.auctionTracker.maxTicks) * 100)));
          progFill.style.width = `${pct}%`;
        } else {
          progFill.style.width = "35%";
        }

        const obNodes = [];
        const hdr = makeEl("div", null, "auction-header-row");
        hdr.appendChild(createItemGlyphSVG(String(ob.item_type || "")));
        const hdrMeta = document.createElement("div");
        hdrMeta.appendChild(makeEl("strong", String(ob.item_type || "")));
        hdrMeta.appendChild(document.createTextNode(" "));
        hdrMeta.appendChild(makeEl("span", ob.status, "badge"));
        hdr.appendChild(hdrMeta);
        obNodes.push(hdr);

        obNodes.push(
          makeEl(
            "div",
            `Reserve: $${Number(ob.reserve_price).toFixed(2)} | Current: $${Number(ob.current_price).toFixed(2)}`,
            "muted num"
          )
        );

        if (ob.result) {
          const resDiv = makeEl("div", null, "num");
          resDiv.style.marginTop = "3px";
          resDiv.appendChild(document.createTextNode("Winner: "));
          resDiv.appendChild(makeEl("strong", ob.result.winner_id || "NONE"));
          resDiv.appendChild(document.createTextNode(" @ "));
          resDiv.appendChild(makeEl("strong", `$${Number(ob.result.clearing_price).toFixed(2)}`));
          obNodes.push(resDiv);
        }

        const bids = Array.isArray(ob.bids)
          ? [...ob.bids].sort((x, y) => Number(y.amount || 0) - Number(x.amount || 0))
          : [];
        if (bids.length === 0) {
          obNodes.push(makeEl("div", "No bids submitted", "muted"));
        } else {
          for (const b of bids) {
            const row = makeEl("div", null, "bid-row");
            const left = makeEl("span", null, "agent-id-wrap");
            const dot = makeEl("span", null, "color-dot");
            dot.style.background = getAgentColor(b.agent_id, 0);
            left.appendChild(dot);
            left.appendChild(document.createTextNode(String(b.agent_id || "")));
            row.appendChild(left);
            const right = makeEl("strong", `$${Number(b.amount).toFixed(2)}${b.accept_dutch ? " (ACCEPT)" : ""}`, "num");
            row.appendChild(right);
            obNodes.push(row);
          }
        }
        obEl.replaceChildren(...obNodes);
      }

      renderEventTicker();

      const id3El = document.getElementById("id3-panel");
      const traces = (tick.agents || []).filter(a => a.id3_trace);
      if (traces.length === 0) {
        id3El.replaceChildren(makeEl("span", "No ID3DecisionTrace emitted on this tick.", "muted"));
      } else {
        const cards = traces.map((a, idx) => {
          const t = a.id3_trace;
          const card = makeEl("div", null, "trace-card");
          const hdr = makeEl("div", null, "trace-header");
          const aSpan = makeEl("span", `${String(a.agent_id || "")} (${String(t.profile || "")} g${String(t.generation ?? 0)})`);
          aSpan.style.color = getAgentTextColor(a.agent_id, idx);
          hdr.appendChild(aSpan);
          const predSpan = makeEl("span", `${String(t.predicted_class || "")} (${(Number(t.confidence) * 100).toFixed(0)}%)`, "num");
          predSpan.style.color = "var(--status-ok)";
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

    function renderReplayMarkers() {
      const container = document.getElementById("replay-markers");
      if (!container) return;
      if (!state.replayMode) {
        if (state.replayMarkersSig !== "") {
          container.replaceChildren();
          state.replayMarkersSig = "";
        }
        return;
      }
      const total = state.replayMeta ? Number(state.replayMeta.total_frames || 0) : 0;
      const markersLen = Array.isArray(state.replayMarkers) ? state.replayMarkers.length : 0;
      const sig = `${state.replayMeta?.match_id || ""}:${total}:${markersLen}`;
      if (sig === state.replayMarkersSig) return;
      state.replayMarkersSig = sig;

      if (total <= 1 || markersLen === 0) {
        container.replaceChildren();
        return;
      }
      const denom = Math.max(1, total - 1);
      const nodes = state.replayMarkers.map((m) => {
        const tickEl = makeEl("span", null, `replay-marker ${m.kind === "life_loss" ? "is-life-loss" : "is-auction"}`);
        const pct = Math.max(0, Math.min(100, (Number(m.frame_index || 0) / denom) * 100));
        tickEl.style.left = `${pct.toFixed(2)}%`;
        tickEl.setAttribute("title", String(m.label || `Frame ${m.frame_index}`));
        tickEl.setAttribute("data-frame-index", String(m.frame_index));
        return tickEl;
      });
      container.replaceChildren(...nodes);
    }

    function syncReplayUI() {
      const total = state.replayMeta ? Number(state.replayMeta.total_frames || 0) : 0;
      const slider = document.getElementById("replay-slider");
      slider.max = String(Math.max(0, total - 1));
      slider.value = String(Math.min(state.replayIndex, Math.max(0, total - 1)));
      document.getElementById("replay-counter").textContent = total > 0 ? `${state.replayIndex + 1} / ${total}` : "0 / 0";
      document.getElementById("replay-status").textContent = state.replayMode ? `REPLAY (${state.replayMeta?.match_id || "-"})` : "LIVE STREAM";
      document.getElementById("btn-replay-play").textContent = state.replayPlaying ? "Pause" : "Play";
      renderReplayMarkers();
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
      updateTrackingFromTick(frame.tick);
      pushTickEvents(frame.tick);
      state.replayRemainingCoins = Array.isArray(frame.remaining_coin_positions) ? frame.remaining_coin_positions : null;
      if (frame.layout) {
        state.layout = frame.layout;
      } else if (state.replayMeta && state.replayMeta.layout) {
        state.layout = state.replayMeta.layout;
      }
      state.dirty.maze = true;
      state.dirty.hud = true;
      state.dirty.tree = true;
    }

    function stopReplayPlayback() {
      if (state.replayTimer) {
        clearInterval(state.replayTimer);
        state.replayTimer = null;
      }
      state.replayPlaying = false;
      state.dirty.hud = true;
    }

    function startReplayPlayback() {
      if (!state.replayMeta || !state.replayMeta.total_frames) return;
      stopReplayPlayback();
      state.replayPlaying = true;
      const speed = Math.max(0.25, Number(state.controls.speed || 1));
      const intervalMs = Math.max(40, Math.round(250 / speed));
      state.replayTimer = setInterval(() => {
        const total = state.replayMeta.total_frames;
        if (state.replayIndex + 1 >= total) {
          stopReplayPlayback();
          return;
        }
        loadReplayFrame(state.replayIndex + 1);
      }, intervalMs);
      state.dirty.hud = true;
    }

    async function loadInitialState() {
      const res = await fetch("/api/state");
      if (!res.ok) return;
      const data = await res.json();
      state.layout = data.layout;
      state.config = data.config || null;
      state.tick = data.tick;
      state.liveTick = data.tick;
      state.summary = data.summary;
      state.humanMode = Boolean(data.human_mode);
      state.humanAgents = Array.isArray(data.human_agents) ? data.human_agents : [];
      if (data.trees) state.trees = data.trees;
      if (data.controls) state.controls = data.controls;
      if (state.tick) {
        updateTrackingFromTick(state.tick);
        pushTickEvents(state.tick);
      }
      if (!state.tick || data.replay_loaded) {
        const metaRes = await fetch("/api/replay/meta").catch(() => null);
        if (metaRes && metaRes.ok) {
          const replayData = await metaRes.json();
          if (replayData.loaded && replayData.meta && Number(replayData.meta.total_frames || 0) > 0) {
            state.replayMeta = replayData.meta;
            state.replayMarkers = Array.isArray(replayData.markers) ? replayData.markers : [];
            if (!state.tick) {
              await loadReplayFrame(0);
              return;
            }
          }
        }
      }
      state.dirty.maze = true;
      state.dirty.hud = true;
      state.dirty.tree = true;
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
        state.pendingTick = tick;
        pushTickEvents(tick);
        state.dirty.maze = true;
        state.dirty.hud = true;
        state.dirty.tree = true;
      };
    }

    function animationLoop(ts) {
      if (state.dirty.hud && state.pendingTick) {
        state.tick = state.pendingTick;
        state.pendingTick = null;
        updateTrackingFromTick(state.tick);
      }
      if (!document.hidden) {
        const isLiveAnimated = Boolean(state.tick && !state.controls.paused && !state.replayMode) || state.replayPlaying;
        if (state.dirty.maze || isLiveAnimated) {
          renderMaze(ts);
          state.dirty.maze = false;
        }
      }
      if (state.dirty.hud) {
        syncControlUI();
        syncReplayUI();
        renderPanels();
        state.dirty.hud = false;
      }
      if (state.dirty.tree) {
        renderTreeSVG(state.tick);
        renderId3Breadcrumb(state.tick);
        state.dirty.tree = false;
      }
      requestAnimationFrame(animationLoop);
    }

    document.getElementById("btn-pause").addEventListener("click", () => sendControl("pause"));
    document.getElementById("btn-resume").addEventListener("click", () => sendControl("resume"));
    document.getElementById("sel-speed").addEventListener("change", (e) => {
      sendControl("speed", Number(e.target.value)).then(() => {
        if (state.replayPlaying) startReplayPlayback();
      });
    });
    document.getElementById("sel-focus").addEventListener("change", (e) => {
      const val = e.target.value;
      if (val === "all") {
        if (state.inspectedAgentId && !String(state.inspectedAgentId).startsWith("tree:")) {
          state.inspectedAgentId = null;
        }
      } else {
        state.inspectedAgentId = val;
        const treeSel = document.getElementById("sel-tree-agent");
        if (treeSel && [...treeSel.options].some(o => o.value === val)) {
          treeSel.value = val;
        }
      }
      sendControl("focus", val);
      state.dirty.hud = true;
      state.dirty.tree = true;
    });
    document.getElementById("sel-tree-agent").addEventListener("change", (e) => {
      const val = e.target.value;
      state.inspectedAgentId = val;
      if (val && !String(val).startsWith("tree:")) {
        sendControl("focus", val);
      }
      state.dirty.hud = true;
      state.dirty.tree = true;
    });
    document.getElementById("btn-human-toggle").addEventListener("click", () => {
      state.showHumanDock = !state.showHumanDock;
      state.dirty.hud = true;
      state.dirty.maze = true;
    });
    document.getElementById("btn-replay-toggle").addEventListener("click", () => {
      state.showReplayDock = !state.showReplayDock;
      state.dirty.hud = true;
      state.dirty.maze = true;
    });
    document.getElementById("btn-theme-toggle").addEventListener("click", () => {
      toggleTheme();
    });

    document.getElementById("agents-list").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-inspect-agent]");
      if (!btn) return;
      const agentId = btn.getAttribute("data-inspect-agent");
      if (!agentId) return;
      const curActive = (state.inspectedAgentId && !String(state.inspectedAgentId).startsWith("tree:"))
        ? state.inspectedAgentId
        : state.controls.focus_agent_id;
      const nextAgent = curActive === agentId ? null : agentId;
      state.inspectedAgentId = nextAgent;
      const treeSel = document.getElementById("sel-tree-agent");
      if (nextAgent && [...treeSel.options].some(o => o.value === nextAgent)) {
        treeSel.value = nextAgent;
      }
      sendControl("focus", nextAgent || "all");
      state.dirty.maze = true;
      state.dirty.hud = true;
      state.dirty.tree = true;
    });

    (function initCanvasStageObserver() {
      const stage = document.getElementById("canvas-stage");
      function updateStageSize(rect) {
        if (!rect) return;
        const w = Number(rect.width || 0);
        const h = Number(rect.height || 0);
        if (w !== state.stageSize.width || h !== state.stageSize.height) {
          state.stageSize.width = w;
          state.stageSize.height = h;
          state.dirty.maze = true;
        }
      }
      if (stage) {
        updateStageSize(stage.getBoundingClientRect());
        if (typeof ResizeObserver === "function") {
          const ro = new ResizeObserver((entries) => {
            for (const entry of entries) {
              updateStageSize(entry.contentRect);
            }
          });
          ro.observe(stage);
        }
      }
      window.addEventListener("resize", () => {
        if (stage) updateStageSize(stage.getBoundingClientRect());
        state.dirty.maze = true;
      });
    })();

    (function initTreeViewportControls() {
      const vp = document.getElementById("tree-viewport");
      const svg = document.getElementById("id3-tree-svg");
      const focusChk = document.getElementById("toggle-tree-focus");

      function zoomTreeCenter(factor) {
        const tv = state.treeView;
        const minW = Math.min(320, tv.worldW);
        const maxW = tv.worldW * 2.5;
        const nextW = Math.max(minW, Math.min(maxW, tv.vw * factor));
        const actualScale = nextW / Math.max(1, tv.vw);
        const nextH = tv.vh * actualScale;
        tv.vx += (tv.vw - nextW) * 0.5;
        tv.vy += (tv.vh - nextH) * 0.5;
        tv.vw = nextW;
        tv.vh = nextH;
        tv.userAdjusted = true;
        tv.focusActive = false;
        if (focusChk) focusChk.checked = false;
        applyTreeViewBox(svg);
      }

      document.getElementById("btn-tree-zoom-in").addEventListener("click", () => zoomTreeCenter(0.8));
      document.getElementById("btn-tree-zoom-out").addEventListener("click", () => zoomTreeCenter(1.25));
      document.getElementById("btn-tree-reset").addEventListener("click", () => {
        state.treeView.focusActive = false;
        if (focusChk) focusChk.checked = false;
        fitFullTree();
        applyTreeViewBox(svg);
      });
      if (focusChk) {
        focusChk.addEventListener("change", (e) => {
          state.treeView.focusActive = Boolean(e.target.checked);
          if (!state.treeView.focusActive && !state.treeView.userAdjusted) {
            fitFullTree();
          }
          state.dirty.tree = true;
        });
      }

      vp.addEventListener("wheel", (e) => {
        e.preventDefault();
        const rect = vp.getBoundingClientRect();
        const fx = rect.width > 0 ? Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) : 0.5;
        const fy = rect.height > 0 ? Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)) : 0.5;
        const scale = e.deltaY < 0 ? 0.85 : 1.18;
        const tv = state.treeView;
        const minW = Math.min(320, tv.worldW);
        const maxW = tv.worldW * 2.5;
        const nextW = Math.max(minW, Math.min(maxW, tv.vw * scale));
        const actualScale = nextW / Math.max(1, tv.vw);
        const nextH = tv.vh * actualScale;
        tv.vx += (tv.vw - nextW) * fx;
        tv.vy += (tv.vh - nextH) * fy;
        tv.vw = nextW;
        tv.vh = nextH;
        tv.userAdjusted = true;
        tv.focusActive = false;
        if (focusChk) focusChk.checked = false;
        applyTreeViewBox(svg);
      }, { passive: false });

      vp.addEventListener("mousedown", (e) => {
        if (e.button !== 0) return;
        const tv = state.treeView;
        tv.dragging = true;
        tv.dragClientX = e.clientX;
        tv.dragClientY = e.clientY;
        tv.dragStartVx = tv.vx;
        tv.dragStartVy = tv.vy;
        vp.classList.add("dragging");
      });

      vp.addEventListener("mousemove", (e) => {
        const tv = state.treeView;
        if (!tv.dragging) return;
        const rect = vp.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const dx = e.clientX - tv.dragClientX;
        const dy = e.clientY - tv.dragClientY;
        tv.vx = tv.dragStartVx - (dx / rect.width) * tv.vw;
        tv.vy = tv.dragStartVy - (dy / rect.height) * tv.vh;
        if (Math.hypot(dx, dy) > 2) {
          tv.userAdjusted = true;
          tv.focusActive = false;
          if (focusChk) focusChk.checked = false;
        }
        applyTreeViewBox(svg);
      });

      function endDrag() {
        if (!state.treeView.dragging) return;
        state.treeView.dragging = false;
        vp.classList.remove("dragging");
      }
      vp.addEventListener("mouseup", endDrag);
      vp.addEventListener("mouseleave", endDrag);
    })();

    document.getElementById("toggle-heatmap").addEventListener("change", (e) => {
      state.showHeatmap = Boolean(e.target.checked);
      state.dirty.maze = true;
    });

    for (const btn of document.querySelectorAll("[data-dir]")) {
      btn.addEventListener("click", () => sendHumanMove(btn.getAttribute("data-dir")));
    }
    document.getElementById("btn-human-bid").addEventListener("click", () => sendHumanBid(false));
    document.getElementById("btn-human-dutch").addEventListener("click", () => sendHumanBid(true));
    document.getElementById("human-bid-amount").addEventListener("input", () => {
      state.dirty.hud = true;
    });
    document.getElementById("human-agent-id").addEventListener("input", () => {
      state.dirty.hud = true;
    });
    document.getElementById("btn-space-action").addEventListener("click", () => {
      const ob = state.tick ? state.tick.auction_order_book : null;
      if (!ob || ob.status !== "OPEN") return;
      sendHumanBid(ob.auction_type === "DUTCH");
    });

    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const activeEl = document.activeElement;
      const tag = activeEl ? activeEl.tagName : "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (activeEl && activeEl.isContentEditable)) {
        return;
      }
      if (e.key === "h" || e.key === "H") {
        if (e.repeat) return;
        const hmChk = document.getElementById("toggle-heatmap");
        state.showHeatmap = !state.showHeatmap;
        hmChk.checked = state.showHeatmap;
        state.dirty.maze = true;
        return;
      }
      if (e.key === "t" || e.key === "T") {
        if (e.repeat) return;
        toggleTheme();
        return;
      }
      if (state.replayMode || !(state.humanMode || state.showHumanDock)) {
        return;
      }
      if (e.key === " ") {
        if (e.repeat || tag === "BUTTON") return;
        e.preventDefault();
        const ob = state.tick ? state.tick.auction_order_book : null;
        if (ob && ob.status === "OPEN") {
          const spaceBtn = document.getElementById("btn-space-action");
          if (spaceBtn && !spaceBtn.disabled) spaceBtn.click();
        } else {
          sendHumanMove("STOP");
        }
        return;
      }
      const keyMap = {
        ArrowUp: "NORTH", w: "NORTH", W: "NORTH",
        ArrowDown: "SOUTH", s: "SOUTH", S: "SOUTH",
        ArrowLeft: "WEST", a: "WEST", A: "WEST",
        ArrowRight: "EAST", d: "EAST", D: "EAST",
        x: "STOP", X: "STOP",
      };
      const dir = keyMap[e.key];
      if (!dir) return;
      if (e.key.startsWith("Arrow")) e.preventDefault();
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
          state.replayMarkers = Array.isArray(data.markers) ? data.markers : [];
          stopReplayPlayback();
          await loadReplayFrame(0);
        } else {
          const err = await res.json().catch(() => ({ error: "Invalid JSONL" }));
          document.getElementById("replay-status").textContent = err.error || "LOAD ERROR";
        }
      };
      reader.readAsText(file);
    });

    document.getElementById("replay-markers").addEventListener("click", (e) => {
      const markerEl = e.target.closest("[data-frame-index]");
      if (!markerEl) return;
      stopReplayPlayback();
      loadReplayFrame(Number(markerEl.getAttribute("data-frame-index")));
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
      startReplayPlayback();
    });
    document.getElementById("btn-replay-live").addEventListener("click", () => {
      stopReplayPlayback();
      state.replayMode = false;
      state.replayRemainingCoins = null;
      if (state.liveTick) {
        state.tick = state.liveTick;
        updateTrackingFromTick(state.tick);
      }
      loadInitialState();
    });

    loadInitialState().then(() => {
      connectStream();
      requestAnimationFrame(animationLoop);
    });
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
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds finite float range") from exc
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


_GAME_CONFIG_DEFAULTS = GameConfig()
_GAME_CONFIG_FIELD_TYPES: dict[str, type] = {
    f.name: type(getattr(_GAME_CONFIG_DEFAULTS, f.name))
    for f in fields(GameConfig)
}


def _parse_game_config(raw: Any) -> GameConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("config must be an object")
    kwargs: dict[str, Any] = {}
    for k, v in raw.items():
        expected_type = _GAME_CONFIG_FIELD_TYPES.get(k)
        if expected_type is None:
            continue
        if expected_type is bool:
            if not isinstance(v, bool):
                raise ValueError(f"config.{k} must be a bool")
            kwargs[k] = v
        elif expected_type is int:
            kwargs[k] = _coerce_int(f"config.{k}", v)
        elif expected_type is float:
            kwargs[k] = _coerce_finite_float(f"config.{k}", v)
        elif expected_type is str:
            if not isinstance(v, str):
                raise ValueError(f"config.{k} must be a str")
            kwargs[k] = v
        else:
            kwargs[k] = v
    return GameConfig(**kwargs)


def _coerce_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds finite float range") from exc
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


def _serialize_bid_fast(bid: Bid) -> dict[str, Any]:
    return {
        "agent_id": bid.agent_id,
        "auction_id": bid.auction_id,
        "amount": bid.amount,
        "accept_dutch": bid.accept_dutch,
    }


def _serialize_auction_result_fast(res: AuctionResult) -> dict[str, Any]:
    return {
        "auction_id": res.auction_id,
        "auction_type": res.auction_type.value,
        "item_type": res.item_type.value,
        "winner_id": res.winner_id,
        "clearing_price": res.clearing_price,
        "winning_bid": res.winning_bid,
        "second_price": res.second_price,
        "all_bids_count": res.all_bids_count,
        "resolved_turn": res.resolved_turn,
        "bids": [_serialize_bid_fast(b) for b in res.bids],
    }


def _serialize_order_book_fast(ob: AuctionOrderBook) -> dict[str, Any]:
    return {
        "auction_id": ob.auction_id,
        "auction_type": ob.auction_type.value,
        "item_type": ob.item_type.value,
        "reserve_price": ob.reserve_price,
        "current_price": ob.current_price,
        "status": ob.status.value,
        "bids": [_serialize_bid_fast(b) for b in ob.bids],
        "result": _serialize_auction_result_fast(ob.result) if ob.result is not None else None,
    }


def _serialize_trace_fast(trace: ID3DecisionTrace) -> dict[str, Any]:
    f = trace.features
    return {
        "tree_id": trace.tree_id,
        "generation": trace.generation,
        "profile": trace.profile.value,
        "features": {
            "ghost_distance": f.ghost_distance.value,
            "life_status": f.life_status.value,
            "wealth_tier": f.wealth_tier.value,
            "auction_item_type": f.auction_item_type.value,
            "fog_uncertainty": f.fog_uncertainty.value,
        },
        "steps": [
            {
                "node_id": s.node_id,
                "attribute": s.attribute,
                "observed_value": s.observed_value,
                "branch_taken": s.branch_taken,
                "entropy": s.entropy,
                "samples": s.samples,
                "info_gain": s.info_gain,
                "operator": s.operator,
                "split_value": s.split_value,
            }
            for s in trace.steps
        ],
        "predicted_class": trace.predicted_class.value,
        "confidence": trace.confidence,
        "leaf_distribution": dict(trace.leaf_distribution),
    }


def _serialize_agent_fast(snap: AgentTelemetrySnapshot) -> dict[str, Any]:
    hm = snap.belief_heatmap
    trace = snap.id3_trace
    return {
        "agent_id": snap.agent_id,
        "profile": snap.profile.value,
        "position": {"row": snap.position.row, "col": snap.position.col},
        "alive": snap.alive,
        "wallet": snap.wallet,
        "lives": snap.lives,
        "turns_survived": snap.turns_survived,
        "score": snap.score,
        "grace_shield_turns": snap.grace_shield_turns,
        "power_pellet_turns": snap.power_pellet_turns,
        "sonar_turns": snap.sonar_turns,
        "emp_turns": snap.emp_turns,
        "move": snap.move.value,
        "planned_path": [{"row": p.row, "col": p.col} for p in snap.planned_path],
        "decision_class": snap.decision_class.value,
        "id3_trace": _serialize_trace_fast(trace) if trace is not None else None,
        "explored_count": snap.explored_count,
        "visible_tiles": [{"row": p.row, "col": p.col} for p in snap.visible_tiles],
        "belief_heatmap": (
            {
                "agent_id": hm.agent_id,
                "ghost_probabilities": {
                    f"{p.row},{p.col}": prob for p, prob in hm.ghost_probabilities.items()
                },
                "rival_probabilities": {
                    f"{p.row},{p.col}": prob for p, prob in hm.rival_probabilities.items()
                },
                "entropy": hm.entropy,
                "turn": hm.turn,
            }
            if hm is not None
            else None
        ),
    }


def _serialize_ghost_fast(ghost: GhostTelemetrySnapshot) -> dict[str, Any]:
    return {
        "ghost_id": ghost.ghost_id,
        "position": {"row": ghost.position.row, "col": ghost.position.col},
        "mode": ghost.mode.value,
        "frightened": ghost.frightened,
        "bribed_target_id": ghost.bribed_target_id,
        "bribe_path": [{"row": p.row, "col": p.col} for p in ghost.bribe_path],
    }


def _serialize_event_fast(ev: GameEvent) -> dict[str, Any]:
    return {
        "event_type": ev.event_type.value,
        "turn": ev.turn,
        "agent_id": ev.agent_id,
        "message": ev.message,
        "metadata": to_json_dict(ev.metadata) if ev.metadata else {},
    }


def _serialize_tick_fast(tick: TelemetryTick) -> dict[str, Any]:
    """Serialize a TelemetryTick to wire JSON dict without generic dataclass reflection."""
    ob = tick.auction_order_book
    return {
        "match_id": tick.match_id,
        "turn": tick.turn,
        "total_money_supply": tick.total_money_supply,
        "remaining_coins": tick.remaining_coins,
        "agents": [_serialize_agent_fast(a) for a in tick.agents],
        "ghosts": [_serialize_ghost_fast(g) for g in tick.ghosts],
        "auction_order_book": _serialize_order_book_fast(ob) if ob is not None else None,
        "events": [_serialize_event_fast(ev) for ev in tick.events],
    }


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
        self._latest_tick_dict: dict[str, Any] | None = None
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
        self._replay_markers: list[dict[str, Any]] = []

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
            self._latest_tick_dict = None
            self._summary = None
            self._stream_frames.clear()
            self._condition.notify_all()

    @staticmethod
    def _materialize_tree_dict(tree_dict: dict[str, Any]) -> dict[str, Any]:
        active_node_set = set(tree_dict.get("active_node_ids") or ())
        active_edge_set = set(tree_dict.get("active_edge_keys") or ())
        return {
            **tree_dict,
            "nodes": [
                {**n, "active": n["node_id"] in active_node_set}
                for n in tree_dict.get("nodes", ())
            ],
            "edges": [
                {
                    **e,
                    "active": (e.get("edge_key") or f"{e['source_id']}->{e['target_id']}")
                    in active_edge_set,
                }
                for e in tree_dict.get("edges", ())
            ],
        }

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

            self._tree_topologies[aid] = {
                **tree_dict,
                "active_node_ids": active_nodes,
                "active_edge_keys": active_edges,
                "predicted_class": trace.predicted_class.value,
                "confidence": trace.confidence,
                "turn": tick.turn,
            }

    def on_tick(self, tick: TelemetryTick) -> None:
        serialized = _serialize_tick_fast(tick)
        with self._condition:
            self._latest_tick = tick
            self._latest_tick_dict = serialized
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
            return {
                k: self._materialize_tree_dict(v)
                for k, v in self._tree_topologies.items()
            }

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
            except (json.JSONDecodeError, ValueError, RecursionError):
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
                except (TypeError, ValueError, OverflowError, RecursionError):
                    layout_obj = None

        config_obj: GameConfig | None = None
        if header_meta and header_meta.get("config") is not None:
            try:
                config_obj = _parse_game_config(header_meta.get("config"))
            except (TypeError, ValueError, OverflowError, RecursionError):
                config_obj = None

        summary_obj: MatchSummary | None = None
        for candidate in (header_meta.get("summary") if header_meta else None, summary_dict):
            if candidate is not None:
                try:
                    summary_obj = _parse_match_summary(candidate)
                    if summary_obj is not None:
                        break
                except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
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
        try:
            meta_dict = to_json_dict(meta)
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise ValueError(f"Invalid replay metadata: {exc}") from exc

        markers: list[dict[str, Any]] = []
        prev_lives: dict[str, int] = {}
        for idx, frame in enumerate(frames):
            turn = int(frame["turn"])
            tick_dict = frame.get("tick")
            if not isinstance(tick_dict, Mapping):
                continue

            events = tick_dict.get("events")
            auction_label: str | None = None
            life_label: str | None = None

            if isinstance(events, Sequence) and not isinstance(events, (str, bytes)):
                for ev in events:
                    if not isinstance(ev, Mapping):
                        continue
                    ev_type = str(ev.get("event_type", ""))
                    if ev_type in ("AUCTION_OPENED", "AUCTION_CLEARED") and auction_label is None:
                        ev_msg = str(ev.get("message") or "").strip()
                        auction_label = ev_msg if ev_msg else f"T{turn} {ev_type}"
                    elif ev_type in ("AGENT_DIED", "AGENT_RESPAWNED") and life_label is None:
                        ev_msg = str(ev.get("message") or "").strip()
                        aid = ev.get("agent_id")
                        life_label = ev_msg if ev_msg else f"T{turn} {aid or 'agent'} {ev_type}"

            ob = tick_dict.get("auction_order_book")
            if ob is not None and auction_label is None:
                if isinstance(ob, Mapping):
                    atype = str(ob.get("auction_type") or "AUCTION")
                    itype = str(ob.get("item_type") or "")
                    auction_label = f"T{turn} {atype} {itype}".strip()
                else:
                    auction_label = f"T{turn} AUCTION"

            agents = tick_dict.get("agents")
            if isinstance(agents, Sequence) and not isinstance(agents, (str, bytes)):
                for agent in agents:
                    if not isinstance(agent, Mapping):
                        continue
                    aid = agent.get("agent_id")
                    lives = agent.get("lives")
                    if not isinstance(aid, str) or isinstance(lives, bool) or not isinstance(lives, int):
                        continue
                    prev = prev_lives.get(aid)
                    if prev is not None and lives < prev and life_label is None:
                        life_label = f"T{turn} {aid} life {prev}->{lives}"
                    prev_lives[aid] = lives

            if auction_label is not None:
                markers.append(
                    {
                        "frame_index": idx,
                        "turn": turn,
                        "kind": "auction",
                        "label": auction_label,
                    }
                )
            if life_label is not None:
                markers.append(
                    {
                        "frame_index": idx,
                        "turn": turn,
                        "kind": "life_loss",
                        "label": life_label,
                    }
                )

        with self._lock:
            self._replay_frames = frames
            self._replay_meta = meta
            self._replay_meta_dict = meta_dict
            self._replay_markers = markers

        return meta

    def get_replay_meta(self) -> dict[str, Any]:
        with self._lock:
            if self._replay_meta_dict is None:
                return {"loaded": False, "meta": None}
            return {
                "loaded": True,
                "meta": dict(self._replay_meta_dict),
                "markers": list(self._replay_markers),
            }

    # ------------------------------------------------------------------
    # State & Control Helpers
    # ------------------------------------------------------------------

    def _build_state_payload(self) -> dict[str, Any]:
        with self._lock:
            human_mode = (
                self._allowed_human_agent_ids is not None
                and len(self._allowed_human_agent_ids) > 0
            )
            human_agents = (
                sorted(self._allowed_human_agent_ids)
                if self._allowed_human_agent_ids is not None
                else []
            )
            return {
                "match_id": self._match_id,
                "layout": to_json_dict(self._layout) if self._layout is not None else None,
                "config": to_json_dict(self._config) if self._config is not None else None,
                "tick": self._latest_tick_dict,
                "summary": to_json_dict(self._summary) if self._summary is not None else None,
                "trees": {
                    k: self._materialize_tree_dict(v)
                    for k, v in self._tree_topologies.items()
                },
                "controls": dict(self._controls),
                "human_mode": human_mode,
                "human_agents": human_agents,
                "replay_loaded": self._replay_meta_dict is not None,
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
                try:
                    speed_val = float(value)
                except OverflowError:
                    return False, "speed value must be > 0 and finite"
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
        raw_bytes = request.stream.read(max_body_bytes + 1)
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
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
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
            except (TypeError, ValueError, OverflowError) as exc:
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
            except (TypeError, ValueError, OverflowError, RecursionError) as exc:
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
