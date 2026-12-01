# Pacman Market Survival: Cyber-Arena

A competitive multi-agent simulation arena combining **Fog-of-War maze navigation**, **algorithmic search and Minimax Alpha-Beta evasion**, **dynamic Vickrey and Dutch item auctions**, and **generational ID3 decision tree evolution** driven by realized return on investment (ROI).

Four autonomous Pacman agents compete simultaneously on a static grid maze populated with coins and patrolling ghosts. Agents observe only what lies inside their Manhattan Fog-of-War radius (`R = 4`, expandable map-wide with `SONAR_RADAR`), allocate scarce coin liquidity across periodic and emergency auctions, and log every decision trace for telemetry, analytics, and evolutionary tree training.

---

## Architecture Overview

Cyber-Arena enforces strict vertical-lane isolation: `core/contracts.py` depends exclusively on the Python 3.11+ standard library and defines all immutable dataclasses, enums, protocols, scoring rules, and JSON serializers. None of the isolated lanes (`engine/`, `market/`, `brain/`, `telemetry/`, `agents/`) import one another directly; `arena.py` acts as the composition root, and `main.py` exposes the CLI.

```mermaid
flowchart TB
    CLI["main.py (CLI Entry Point)"] --> ARENA["arena.py (CyberArena Composition Root)"]

    ARENA --> ENGINE["engine/ (Lane 1: MazeEngine, PathPlanner, Layouts)"]
    ARENA --> MARKET["market/ (Lane 2: Auctioneer, Inflation, Effects)"]
    ARENA --> BRAIN["brain/ (Lane 3: ID3DecisionTree, Entropy, EvolutionPipeline)"]
    ARENA --> TELEMETRY["telemetry/ (Lane 4: Collector, HeadlessRunner, Analytics, Flask SSE)"]
    ARENA --> AGENTS["agents/ (BaselineCyberAgent & 4 Competitive Variants)"]

    ENGINE --> CONTRACTS["core/contracts.py (Stdlib-Only Immutable Contracts & Protocols)"]
    MARKET --> CONTRACTS
    BRAIN --> CONTRACTS
    TELEMETRY --> CONTRACTS
    AGENTS --> CONTRACTS
    ARENA --> CONTRACTS
```

---

## Turn Lifecycle (Non-Blocking Loop)

Each turn `T` executes deterministically inside `CyberArena.run_match()` without blocking on I/O:

```mermaid
sequenceDiagram
    participant Arena as "CyberArena.run_match"
    participant Market as "Auctioneer (Lane 2)"
    participant Engine as "MazeEngine (Lane 1)"
    participant Agent as "AgentPolicy + PathPlanner + ID3"
    participant Telemetry as "TelemetrySink (Lane 4)"

    Arena->>Market: "maybe_open_auction(turn, total_money_supply, low_life_count)"
    Market-->>Arena: "PublicAuctionState or None"

    loop For each living agent
        Arena->>Engine: "build_observation(agent_id, public_auction, market_avg_price)"
        Engine-->>Arena: "Fog-filtered AgentObservation"
        Arena->>Agent: "decide(observation)"
        Agent->>Agent: "discretize_features -> ID3DecisionTree.predict"
        Agent->>Agent: "PathPlanner (Minimax AB / A* / BFS) + Bid sizing"
        Agent-->>Arena: "AgentAction (move, bid, planned_path, id3_trace)"
        opt Valid bid on open auction
            Arena->>Market: "submit_bid(bid, wallet)"
        end
    end

    Arena->>Market: "step_auction(turn, living_agent_wallets)"
    Market-->>Arena: "AuctionOrderBook and optional AuctionResult"
    opt Auction cleared with winner
        Arena->>Engine: "debit_wallet and apply_auction_item"
    end

    Arena->>Engine: "step(move_actions)"
    Engine-->>Arena: "Movement, coin pickups, ghost AI, collisions, timers"

    opt Telemetry sinks attached
        Arena->>Telemetry: "on_tick(TelemetryTick)"
    end
```

---

## Mathematical Formulations

### 1. Shannon Entropy & Information Gain (`brain/entropy.py`)

Given a sample set $S$ with class distribution $p_i = \frac{\vert{}S_i\vert{}}{\vert{}S\vert{}}$ over decision classes $i \in \{1, \dots, c\}$, the Shannon entropy $H(S)$ in bits is:

$$H(S) = -\sum_{i=1}^{c} p_i \log_2(p_i) \quad \text{with } H(\emptyset) = 0 \text{ and } H(S) = 0 \text{ when } c \le 1$$

For any discrete attribute $A \in \{\text{ghost-distance}, \text{life-status}, \text{wealth-tier}, \text{auction-item-type}, \text{fog-uncertainty}\}$ partitioning $S$ into subsets $\{S_v\}_{v \in \text{Values}(A)}$, the Information Gain is:

$$IG(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{\vert{}S_v\vert{}}{\vert{}S\vert{}} H(S_v)$$

`ID3DecisionTree` selects the split attribute maximizing $IG(S, A)$ with deterministic canonical ordering, applies gain pruning (`prune_by_gain`), and performs bottom-up reduced-error pruning (`post_prune_validation`) against a 20% held-out validation split.

### 2. Dynamic Liquidity Inflation & Reserve Pricing (`market/inflation.py`)

Reserve prices adapt smoothly to total living-agent liquidity $M_{\text{supply}} = \sum_{a \text{ alive}} \text{Wallet}_a$ relative to `baseline_money_supply` ($B = 120.0$) and sensitivity `inflation_alpha` ($\alpha = 0.5$):

$$\mu(M_{\text{supply}}) = \max\left(0.5,\; 1.0 + \alpha \cdot \left(\frac{M_{\text{supply}}}{\max(1.0, B)} - 1.0\right)\right)$$

$$P_{\text{reserve}}(\text{item}) = \max\left(1.0,\; \text{round}\left(P_{\text{base}}(\text{item}) \cdot \mu(M_{\text{supply}}),\; 2\right)\right)$$

Base catalog prices (`ITEM_CATALOG` in `core/contracts.py`): `SONAR_RADAR = 22.0`, `POWER_PELLET = 30.0`, `EMP_SABOTAGE = 30.0`, `GHOST_BRIBE = 35.0`, `EXTRA_LIFE = 45.0`.

### 3. Auction Clearing Rules (`market/auctioneer.py`)

Auctions open periodically every `auction_interval = 30` turns (`turn > 0`) or via an emergency trigger when at least `emergency_low_life_agents = 2` living agents have `lives <= 1` (subject to `emergency_cooldown_turns = 8`, with 70% item weight on `EXTRA_LIFE`). Mechanisms alternate deterministically between **Vickrey** (even auction index) and **Dutch** (odd auction index):

- **Vickrey (Second-Price Sealed-Bid, `vickrey_window_ticks = 1`)**:
  - Eligible bids satisfy $b_i \ge P_{\text{reserve}}$ and $\text{Wallet}_i \ge b_i$.
  - Winner $i^* = \arg\max_{i \in \mathcal{E}} b_i$ (tie-broken deterministically via `tied[turn % len(tied)]`).
  - Clearing price:

$$P_{\text{clear}} = \begin{cases} P_{\text{reserve}}, & \vert{}\mathcal{E}\vert{} = 1 \\ \max\left(\max_{j \in \mathcal{E} \setminus \{i^*\}} b_j,\; P_{\text{reserve}}\right), & \vert{}\mathcal{E}\vert{} \ge 2 \end{cases}$$

- **Dutch (Descending Clock, `dutch_duration_ticks = 5`)**:
  - Opens at $P_{\text{start}} = \text{round}(2.0 \cdot P_{\text{reserve}}, 2)$ (or $P_{\text{reserve}}$ if `dutch_duration_ticks <= 1`).
  - Clears immediately at `current_price` on the first tick where one or more solvent agents submit `accept_dutch=True` with $b_i \ge P_{\text{current}}$ and $\text{Wallet}_i \ge \max(P_{\text{current}}, b_i)$ (tie-broken via `claims[turn % len(claims)]`).
  - If unclaimed, price descends linearly toward $P_{\text{reserve}}$:

$$P(t_{\text{rem}}) = \max\left(P_{\text{reserve}},\; \text{round}\left(P_{\text{reserve}} + (P_{\text{start}} - P_{\text{reserve}}) \cdot \frac{t_{\text{rem}} - 1}{T - 1},\; 2\right)\right)$$

  - Expires unsold if $t_{\text{rem}}$ reaches `0`.

### 4. Official Match Score (`core/contracts.py`)

At every tick and at match completion, each agent's official competitive score is computed by `compute_score`:

$$\text{Score} = \text{Wallet} + (0.3 \times \text{Turns Survived}) + (10 \times \text{Remaining Lives})$$

Standings rank agents by descending `final_score`, then `turns_survived`, `remaining_lives`, `final_wallet`, and ascending `agent_id`.

---

## Phase 4 Empirical Results & Gen-3 Champion Tree

### 100-Match Competitive Variant Tournament

Evaluating the four specialized agent variants (`agents.VARIANT_CLASSES`: `agents/variant_1.py`–`agents/variant_4.py`) across 100 matches (`CyberArena()` with default `agents/champion_gen3.json`, `seeds=42..141`, `max_turns=300`, cyclic spawn-slot rotation) demonstrates the decisive advantage of capital preservation and auction sniping over aggressive spending:

| Rank | Agent Variant | Behavior Profile | Mean Score | Win Rate | Strategy Highlights |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **#1** | `EconomicSpeculatorAgent` | `SPECULATOR` | **190.85** | **73%** | Strict wallet caps (`35%` standard / `50%` survival / `85%` critical `EXTRA_LIFE`), Dutch sniping at `<= 1.15x` reserve, ghost-risk coin routing |
| **#2** | `AdaptiveHybridAgent` | `BALANCED` | **147.66** | **21%** | Dynamic low-life evasion margin (`R = 4`, depth `4`), inverse-inflation bid shading, late-game spend throttling |
| **#3** | `InfoSabotageTacticianAgent` | `SURVIVOR` | **123.96** | **3%** | Prioritizes `SONAR_RADAR` + `EMP_SABOTAGE` against nearby rivals and dense coin-cluster A* routing |
| **#4** | `AggressivePredatorAgent` | `PREDATOR` | **122.93** | **3%** | High bid factors (`0.90` / `0.55`) and depth-4 ghost hunting; frequently over-spends wallet liquidity |

### Gen-3 Champion ID3 Tree (`agents/champion_gen3.json`)

The default tree loaded by `CyberArena` (`load_default_trees()` in `arena.py`) is the evolved Generation-3 Speculator tree:

- **Tree ID**: `speculator_gen3` (`generation = 3`, `profile = "SPECULATOR"`)
- **Structure**: **34 nodes** total, **23 leaf nodes**, **maximum depth = 5**
- **Root Split**: `ghost_distance` ($n = 915$, $H = 1.771$ bits, $IG = 0.969$ bits), branching into `CRITICAL`, `NEAR`, and `SAFE` subtrees before refining on `auction_item_type`, `wealth_tier`, `life_status`, and `fog_uncertainty`.

---

## Project Structure

```text
pacman-cyber-arena/
├── .gitignore
├── main.py                        # CLI entry point (--headless, --visual, --evolve, --tournament)
├── arena.py                       # CyberArena composition root & match/evolution/tournament orchestrator
├── requirements.txt               # Third-party Python dependencies
├── README.md                      # Project documentation
├── test_integration.py            # End-to-end integration & AST lane-isolation tests
├── core/
│   ├── __init__.py
│   ├── contracts.py               # Stdlib-only immutable contracts, enums, protocols, scoring
│   └── test_contracts.py
├── engine/
│   ├── __init__.py
│   ├── layouts.py                 # ASCII maze parser & DEFAULT_ARENA_LAYOUT
│   ├── search.py                  # Fog-scoped BFS, DFS, A*, and Minimax Alpha-Beta PathPlanner
│   ├── world.py                   # MazeEngine physics, Fog of War, ghosts, collisions, items
│   └── test_engine.py
├── market/
│   ├── __init__.py
│   ├── auctioneer.py              # Vickrey & Dutch auction state machine
│   ├── effects.py                 # Timed ActiveEffect lifecycle tracker
│   ├── inflation.py               # Dynamic liquidity-driven inflation & reserve pricing
│   └── test_market.py
├── brain/
│   ├── __init__.py
│   ├── entropy.py                 # Shannon entropy, information gain, continuous discretization
│   ├── id3.py                     # ID3DecisionTree fitting, pruning, traces, ASCII/Mermaid/JSON export
│   ├── evolution.py               # Top-25% survivor selection, ROI relabeling, EvolutionPipeline
│   └── test_brain.py
├── telemetry/
│   ├── __init__.py
│   ├── analytics.py               # Gini index, item ROI, win-rate evolution PNG charts
│   ├── collector.py               # Bounded O(1) TelemetryCollector & JSONL exporter
│   ├── dashboard.py               # Thread-safe Flask + SSE + HTML5 Canvas live dashboard
│   ├── headless.py                # Decoupled HeadlessRunner & HeadlessBatchReport
│   └── test_telemetry.py
└── agents/
    ├── __init__.py                # VARIANT_CLASSES registry
    ├── baseline_agent.py          # BaselineCyberAgent (ID3 + PathPlanner + bidding)
    ├── variant_1.py               # AggressivePredatorAgent
    ├── variant_2.py               # EconomicSpeculatorAgent
    ├── variant_3.py               # InfoSabotageTacticianAgent
    ├── variant_4.py               # AdaptiveHybridAgent
    ├── champion_gen3.json         # Evolved Gen-3 champion ID3 tree (speculator_gen3)
    └── test_variants.py
```

---

## Installation & Usage

Requires **Python 3.11+**.

```bash
pip install -r requirements.txt
```

### CLI Modes (`python main.py --help`)

1. **Headless Batch Simulation (default mode)** — high-speed simulation with optional PNG analytics charts:
   ```bash
   python main.py --headless --matches 50 --seed 42 --max-turns 300
   python main.py --headless --matches 25 --seed 42 --charts-dir outputs/charts
   ```

2. **Live Visual Dashboard** — streams `TelemetryTick` frames over Server-Sent Events (SSE) to an interactive HTML5 Canvas UI with Pause/Resume, playback speed (`0.5x`–`10x`), Fog Focus selector, Auction Order Book, and live ID3 decision traces:
   ```bash
   python main.py --visual --seed 42 --host 127.0.0.1 --port 5000 --tick-delay 0.15
   ```
   Open `http://127.0.0.1:5000/` in your browser while the match runs.

3. **Generational ID3 ROI Evolution** — runs multi-generation batches, relabels top-25% elite logs by realized ROI, trains pruned ID3 trees, and exports per-generation JSON trees and PNG charts:
   ```bash
   python main.py --evolve --generations 3 --matches-per-gen 10 --seed 42 --output-dir outputs/evo
   ```

4. **Profile Evaluation Tournament** — runs matches using `BaselineCyberAgent` across profiles (optionally loading evolved JSON trees from `--trees-dir`; use `CyberArena(..., agent_factory=...)` with `agents.VARIANT_CLASSES` to pit the four specialized variant subclasses against each other):
   ```bash
   python main.py --tournament --matches 100 --seed 42
   python main.py --tournament --matches 50 --seed 42 --trees-dir outputs/evo
   ```

5. **Run Full Test Suite**:
   ```bash
   pytest -v
   ```
