# Pacman Market Survival: Cyber-Arena v2.0

A competitive multi-agent simulation arena combining **Fog-of-War maze navigation**, **Bayesian spatial belief tracking**, **UCB1 Monte Carlo Tree Search (MCTS) and Minimax Alpha-Beta evasion**, **dynamic Vickrey and Dutch auctions with opponent liquidity modeling**, **progressive economic meta rebalancing**, **human-in-the-loop & replay web tooling**, and **generational ID3 decision tree evolution** driven by realized return on investment (ROI).

Four autonomous Pacman agents (or three AI rivals plus a human operator in `--human` mode) compete simultaneously on a static grid maze populated with coins and patrolling ghosts. Agents observe only what lies inside their Manhattan Fog-of-War radius (`R = 4`, expandable map-wide with `SONAR_RADAR`), maintain observer-scoped spatial probability heatmaps over hidden ghosts and rivals, allocate scarce coin liquidity across periodic and emergency auctions, and export immutable decision traces, belief heatmaps, and replay frames for telemetry and evolutionary tree training.

---

## v2.0 Feature Highlights

- **Bayesian Spatial Belief Map ([agents/belief.py](agents/belief.py) — `BayesianBeliefTracker`)**: Maintains normalized Markov-diffused ghost and rival spatial probability distributions conditioned strictly on legal `AgentObservation` signals (`R = 4` FoV / `SONAR_RADAR` sightings, cleared visible empty tiles, and observed coin disappearances inside FoV), exporting immutable `BeliefHeatmap` telemetry with finite Shannon entropy.
- **Opponent Liquidity Modeling ([agents/auction_modeler.py](agents/auction_modeler.py) — `OpponentAuctionModeler`)**: Estimates rival wallet liquidity and empirical clearing-to-reserve price ratios solely from `PublicAuctionState` and `PublicAuctionSummary` (never reading rival wallets or losing sealed bids), computing bounded Vickrey and Dutch bid-shading multipliers in `[0.65, 1.25]`.
- **Deadline-Bounded UCB1 MCTS Planner ([engine/search.py](engine/search.py) — `MCTSPlanner`, [agents/variant_5_bayesian_mcts.py](agents/variant_5_bayesian_mcts.py) — `BayesianMCTSAgent`)**: Zero-cycle UCB1 Monte Carlo Tree Search (parent-pointer-free `_MCTSNode` with explicit path backpropagation) bounded by a deterministic per-state PRNG and a `1.5 ms` (`0.0015 s`) per-call deadline (`C = sqrt(2)` default in `MCTSPlanner`). `BayesianMCTSAgent` promotes tuned champion defaults (`ucb_c = 0.90`, `rollout_depth = 7`, `simulations = 48`), belief-weighted A* coin routing, and tax-aware bidding.
- **Economic Meta Rebalancing (`--meta-balance`, [market/inflation.py](market/inflation.py) + [engine/world.py](engine/world.py))**: Counters passive coin hoarding with a progressive idle-wallet liquidity tax (`liquidity_tax_threshold=40.0`, `liquidity_tax_rate=0.12`, `liquidity_tax_max_rate=0.35`, `liquidity_tax_interval=5`, emitting self-scoped `LIQUIDITY_TAX_APPLIED` events) paired with late-game ghost pressure (`ghost_pressure_start_turn=90`, `ghost_pressure_interval=8`, adding an extra ghost chase step on pressure ticks).
- **Track B Interactive Engine ([telemetry/dashboard.py](telemetry/dashboard.py), [agents/human_agent.py](agents/human_agent.py))**:
  - **Human-in-the-Loop (`--human`)**: Controls `pacman_0` via `HumanControlledAgent`, `POST /api/human/move`, `POST /api/human/bid`, keyboard WASD/Arrow bindings, and Quick Bid / Dutch Claim UI controls.
  - **Live Interactive SVG ID3 Tree Visualizer**: Exports normalized node-link tree layouts via `build_tree_visual_payload` / `export_graph_payload` and `GET /api/trees`, highlighting active root-to-leaf `ID3DecisionTrace` nodes and edges each turn.
  - **JSONL Match Replay Scrubber & Belief Heatmap Overlay**: Records and loads deterministic `ReplayFrame` JSONL logs (`--record-replay <path>`, `--replay <path>`, `--serve`, `load_replay_jsonl`, `POST /api/replay/load`, `GET /api/replay/meta`, `GET /api/replay/frame/<index>`) with interactive timeline scrubbing and toggleable ghost/rival `BeliefHeatmap` canvas overlays.

---

## Architecture Overview

Cyber-Arena enforces strict vertical-lane isolation: [core/contracts.py](core/contracts.py) depends exclusively on the Python 3.11+ standard library and defines all immutable dataclasses, enums, protocols, anti-cheat observation guards, scoring rules, and JSON serializers. None of the isolated lanes (`engine/`, `market/`, `brain/`, `telemetry/`, `agents/`) import one another directly; [arena.py](arena.py) acts as the composition root, and [main.py](main.py) exposes the CLI.

```mermaid
flowchart TB
    CLI["main.py (CLI: --headless, --visual, --human, --meta-balance, --replay)"] --> ARENA["arena.py (CyberArena Composition Root)"]

    ARENA --> ENGINE["engine/ (Lane 1: MazeEngine, PathPlanner, MCTSPlanner, Ghost Pressure)"]
    ARENA --> MARKET["market/ (Lane 2: Auctioneer, Inflation, Progressive Liquidity Tax, Effects)"]
    ARENA --> BRAIN["brain/ (Lane 3: ID3DecisionTree, SVG Graph Payload, EvolutionPipeline)"]
    ARENA --> TELEMETRY["telemetry/ (Lane 4: Collector, HeadlessRunner, Analytics, Flask SSE/Replay/Human API)"]
    ARENA --> AGENTS["agents/ (Baseline, Variants 1-4, BayesianMCTSAgent, HumanControlledAgent, Belief & Modeler)"]

    ENGINE --> CONTRACTS["core/contracts.py (Stdlib-Only Immutable Contracts, Anti-Cheat Guards & Protocols)"]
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
    participant Agent as "AgentPolicy + Belief + Planners"
    participant Telemetry as "TelemetrySink (Lane 4)"

    Arena->>Market: "maybe_open_auction(turn, total_money_supply, low_life_count)"
    Market-->>Arena: "PublicAuctionState or None"

    loop For each living agent
        Arena->>Engine: "build_observation(agent_id, public_auction, market_avg_price, last_auction_summary)"
        Engine-->>Arena: "Fog-filtered AgentObservation"
        Arena->>Agent: "decide(observation)"
        Agent->>Agent: "BayesianBeliefTracker.update + OpponentAuctionModeler.observe"
        Agent->>Agent: "discretize_features -> ID3DecisionTree.predict"
        Agent->>Agent: "MCTSPlanner / Minimax AB / A* / BFS (or HumanInputProtocol) + Bid sizing"
        Agent-->>Arena: "AgentAction (move, bid, planned_path, id3_trace, algorithm_used)"
        opt Valid bid on open auction
            Arena->>Market: "submit_bid(bid, wallet)"
        end
    end

    Arena->>Market: "step_auction(turn, living_agent_wallets)"
    Market-->>Arena: "AuctionOrderBook and optional AuctionResult"
    opt Auction cleared with winner
        Arena->>Engine: "debit_wallet and apply_auction_item"
    end

    opt Liquidity tax enabled and due on turn
        Arena->>Market: "compute_liquidity_taxes(turn, living_agent_wallets)"
        Market-->>Arena: "Per-agent tax map"
        Arena->>Engine: "apply_liquidity_tax(tax_map) -> self-scoped LIQUIDITY_TAX_APPLIED"
    end

    Arena->>Engine: "step(move_actions)"
    Engine-->>Arena: "Movement, coin pickups, ghost AI + late pressure, collisions, timers"

    opt Telemetry sinks or replay recorder attached
        Arena->>Telemetry: "on_tick(TelemetryTick) + set_tree_topologies + ReplayFrame"
    end
```

---

## Mathematical Formulations

### 1. Shannon Entropy, Information Gain & Belief Uncertainty ([brain/entropy.py](brain/entropy.py), [agents/belief.py](agents/belief.py))

Given a sample set $S$ with class distribution $p_i = \frac{\vert{}S_i\vert{}}{\vert{}S\vert{}}$ over decision classes $i \in \{1, \dots, c\}$, the Shannon entropy $H(S)$ in bits is:

$$H(S) = -\sum_{i=1}^{c} p_i \log_2(p_i) \quad \text{with } H(\emptyset) = 0 \text{ and } H(S) = 0 \text{ when } c \le 1$$

For any discrete attribute $A \in \{\text{ghost-distance}, \text{life-status}, \text{wealth-tier}, \text{auction-item-type}, \text{fog-uncertainty}\}$ partitioning $S$ into subsets $\{S_v\}_{v \in \text{Values}(A)}$, the Information Gain is:

$$IG(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{\vert{}S_v\vert{}}{\vert{}S\vert{}} H(S_v)$$

`ID3DecisionTree` selects the split attribute maximizing $IG(S, A)$ with deterministic canonical ordering, applies gain pruning (`prune_by_gain`), and performs bottom-up reduced-error pruning (`post_prune_validation`) against a 20% held-out validation split.

In `BayesianBeliefTracker`, after 1-step Markov transition diffusion ($0.2$ stay probability, $0.8$ uniform neighbor diffusion, and $0.02 / N$ walkable floor) and FoV sighting/coin-disappearance conditioning, the exported `BeliefHeatmap.entropy` summarizes spatial uncertainty across the normalized ghost belief $B_{\text{ghost}}$ and rival belief $B_{\text{rival}}$:

$$H_{\text{belief}} = \frac{1}{2}\left(H(B_{\text{ghost}}) + H(B_{\text{rival}})\right)$$

### 2. UCB1 Monte Carlo Tree Search ([engine/search.py](engine/search.py) — `MCTSPlanner`)

Within each turn's `1.5 ms` (`0.0015 s`) per-call budget, `MCTSPlanner.mcts_move` builds a parent-pointer-free search tree (`_MCTSNode`) using deterministic turn/position seeding. During tree traversal, child node $j$ is selected by maximizing the UCB1 score:

$$\text{UCB1}(j) = \frac{W_j}{N_j} + C \sqrt{\frac{\ln N_{\text{parent}}}{N_j}}$$

where $W_j$ is cumulative discounted rollout value (`total_value`), $N_j$ is child visit count (`visits`), $N_{\text{parent}}$ is parent visit count, and $C$ is the exploration coefficient (`ucb_c = sqrt(2)` default in `MCTSPlanner`; tuned to `ucb_c = 0.90`, `rollout_depth = 7`, `simulations = 48` in `BayesianMCTSAgent`). Rollouts discount rewards by $0.90^t$ per ply, penalizing visible ghost collisions, high `belief_ghost_probs` tiles, and dead-ends while rewarding coin collection, exploration, and frightened-ghost intercepts.

### 3. Dynamic Liquidity Inflation, Reserve Pricing & Progressive Liquidity Tax ([market/inflation.py](market/inflation.py))

Reserve prices adapt smoothly to total living-agent liquidity $M_{\text{supply}} = \sum_{a \text{ alive}} \text{Wallet}_a$ relative to `baseline_money_supply` ($B = 120.0$) and sensitivity `inflation_alpha` ($\alpha = 0.5$):

$$\mu(M_{\text{supply}}) = \max\left(0.5,\; 1.0 + \alpha \cdot \left(\frac{M_{\text{supply}}}{\max(1.0, B)} - 1.0\right)\right)$$

$$P_{\text{reserve}}(\text{item}) = \max\left(1.0,\; \text{round}\left(P_{\text{base}}(\text{item}) \cdot \mu(M_{\text{supply}}),\; 2\right)\right)$$

Base catalog prices (`ITEM_CATALOG` in [core/contracts.py](core/contracts.py)): `SONAR_RADAR = 22.0`, `POWER_PELLET = 30.0`, `EMP_SABOTAGE = 30.0`, `GHOST_BRIBE = 35.0`, `EXTRA_LIFE = 45.0`.

When economic rebalancing is enabled (`--meta-balance` or `liquidity_tax_rate > 0.0`), `compute_idle_liquidity_tax` levies a progressive tax on balances $W$ above `liquidity_tax_threshold` ($T_{\text{tax}}$) whenever $\text{turn} > 0$ and $\text{turn} \bmod \text{liquidityTaxInterval} = 0$:

$$\text{excess} = \max(0,\; W - T_{\text{tax}})$$

$$r_{\text{eff}} = \min\left(r_{\text{max}},\; r_{\text{base}} \cdot \left(1.0 + \min\left(1.5,\; \frac{\text{excess}}{\max(1.0,\; T_{\text{tax}})}\right)\right)\right)$$

$$\text{Tax}(W) = \min\left(\text{excess},\; \text{round}\left(\text{excess} \cdot r_{\text{eff}},\; 2\right)\right)$$

Under `--meta-balance`, [main.py](main.py) configures `liquidity_tax_threshold=40.0`, `liquidity_tax_rate=0.12`, `liquidity_tax_max_rate=0.35`, `liquidity_tax_interval=5`, `ghost_pressure_start_turn=90`, and `ghost_pressure_interval=8`. Tax deductions emit `LIQUIDITY_TAX_APPLIED` events strictly scoped to the taxed agent's own `AgentObservation`.

### 4. Auction Clearing Rules & Opponent Bid Shading ([market/auctioneer.py](market/auctioneer.py), [agents/auction_modeler.py](agents/auction_modeler.py))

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

`OpponentAuctionModeler` tracks public clearing ratios ($P_{\text{clear}} / P_{\text{reserve}}$) and rival liquidity estimates across turns to produce a bounded bid-shading multiplier $\lambda \in [0.65, 1.25]$ without ever inspecting rival private wallets or losing sealed bids.

### 5. Official Match Score ([core/contracts.py](core/contracts.py))

At every tick and at match completion, each agent's official competitive score is computed by `compute_score`:

$$\text{Score} = \text{Wallet} + (0.3 \times \text{Turns Survived}) + (10 \times \text{Remaining Lives})$$

Standings rank agents by descending `final_score`, then `turns_survived`, `remaining_lives`, `final_wallet`, and ascending `agent_id`.

---

## Empirical Pattern 4 Benchmarks & v2.0 Gen-3 Champion Tree

All empirical benchmarks below were evaluated with deterministic seeds `100..199` and `max_turns = 300` (cyclic spawn-slot rotation across 100 matches).

### 1. v1.0 No Tax vs. v2.0 Meta-Balanced Tax (`--meta-balance`) — 4 v1.0 Specialists (100 Matches)

Introducing progressive idle-liquidity taxation (`--meta-balance`) and late-game ghost pressure cuts passive hoarding dominance (`EconomicSpeculatorAgent` win rate drops from **78.0%** to **50.0%**) and lifts survival/tactical archetypes (`InfoSabotageTacticianAgent` **6.0%** $\to$ **25.0%**, `AggressivePredatorAgent` **3.0%** $\to$ **17.0%**):

#### v1.0 No Tax (100 Matches, `seeds=100..199`, `max_turns=300`)

| Rank | Agent Variant | Behavior Profile | Wins | Win Rate | Mean Score | Mean Wallet | Mean Turns | Mean Lives |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | `EconomicSpeculatorAgent` | `SPECULATOR` | 78/100 | **78.0%** | **187.97** | **102.59** | 235.3 | 1.48 |
| **#2** | `AdaptiveHybridAgent` | `BALANCED` | 13/100 | **13.0%** | **142.70** | 41.56 | 276.5 | 1.82 |
| **#3** | `InfoSabotageTacticianAgent` | `SURVIVOR` | 6/100 | **6.0%** | **123.16** | 22.87 | 284.3 | 1.50 |
| **#4** | `AggressivePredatorAgent` | `PREDATOR` | 3/100 | **3.0%** | **125.84** | 26.03 | 279.7 | 1.59 |

#### v2.0 Meta-Balanced Tax (`--meta-balance`, 100 Matches, `seeds=100..199`, `max_turns=300`)

| Rank | Agent Variant | Behavior Profile | Wins | Win Rate | Mean Score | Mean Wallet | Mean Turns | Mean Lives |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | `EconomicSpeculatorAgent` | `SPECULATOR` | 50/100 | **50.0%** | **85.47** | 33.35 | 170.7 | 0.09 |
| **#2** | `InfoSabotageTacticianAgent` | `SURVIVOR` | 25/100 | **25.0%** | **76.35** | 17.63 | 193.4 | 0.07 |
| **#3** | `AggressivePredatorAgent` | `PREDATOR` | 17/100 | **17.0%** | **77.27** | 12.19 | 213.6 | 0.10 |
| **#4** | `AdaptiveHybridAgent` | `BALANCED` | 8/100 | **8.0%** | **73.40** | 19.73 | 176.2 | 0.08 |

### 2. v2.0 All-5 Meta-Balanced Tournament (100 Matches, Balanced 4-of-5 Rotation)

Evaluating all five competitive archetypes (`BayesianMCTSAgent` + `VARIANT_CLASSES` variants 1–4) under `--meta-balance` (`seeds=100..199`, `max_turns=300`, `80` appearances per archetype via balanced 4-of-5 rotation) establishes `BayesianMCTSAgent` as **Rank #1 in Mean Score (99.15)**, **Mean Wallet (35.74)**, and **Mean Remaining Lives (0.39)**:

| Rank (Mean Score) | Agent Variant | Wins / Apps | Win Rate | Mean Score | Mean Wallet | Mean Turns | Mean Lives |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | `BayesianMCTSAgent` (`variant_5`) | 32/80 | **40.0%** | **99.15** | **35.74** | 198.5 | **0.39** |
| **#2** | `EconomicSpeculatorAgent` (`variant_2`) | 36/80 | **45.0%** | **94.64** | 35.52 | 191.2 | 0.17 |
| **#3** | `AggressivePredatorAgent` (`variant_1`) | 18/80 | **22.5%** | **83.55** | 13.50 | 224.3 | 0.28 |
| **#4** | `InfoSabotageTacticianAgent` (`variant_3`) | 9/80 | **11.2%** | **80.78** | 16.27 | 206.3 | 0.26 |
| **#5** | `AdaptiveHybridAgent` (`variant_4`) | 5/80 | **6.2%** | **80.59** | 14.50 | 212.4 | 0.24 |

### 3. v2.0 Gen-3 Champion ID3 Tree ([agents/champion_v2_gen3.json](agents/champion_v2_gen3.json))

The default tree loaded by `CyberArena` (`load_default_trees()` in [arena.py](arena.py)) is the v2.0 Generation-3 Survivor tree ([agents/champion_v2_gen3.json](agents/champion_v2_gen3.json)), with [agents/champion_gen3.json](agents/champion_gen3.json) retained as the v1.0 fallback:

- **Tree ID**: `survivor_gen3` (`profile = "SURVIVOR"`, `generation = 3`)
- **Structure**: **58 nodes** total, **36 leaf nodes**, **maximum depth = 5**
- **Root Split**: `ghost_distance` ($n = 2008$, $H = 1.839$ bits, $IG = 0.792$ bits), branching across `CRITICAL`, `NEAR`, and `SAFE` subtrees before specializing on `auction_item_type`, `wealth_tier`, `life_status`, and `fog_uncertainty`.

---

## Project Structure

```text
pacman-cyber-arena/
├── .gitignore
├── main.py                        # CLI entry point (--headless, --visual, --human, --meta-balance, --replay, --evolve, --tournament)
├── arena.py                       # CyberArena composition root, Replay/Human/MCTS wiring & match/evolution/tournament orchestrator
├── requirements.txt               # Third-party Python dependencies (numpy, matplotlib, flask, pytest)
├── README.md                      # Project documentation
├── test_integration.py            # End-to-end integration & AST lane-isolation tests
├── core/
│   ├── __init__.py
│   ├── contracts.py               # Stdlib-only immutable contracts (BeliefHeatmap, HumanCommand, TreeVisualPayload, ReplayFrame, etc.)
│   └── test_contracts.py
├── engine/
│   ├── __init__.py
│   ├── layouts.py                 # ASCII maze parser & DEFAULT_ARENA_LAYOUT
│   ├── search.py                  # Fog-scoped BFS, DFS, A*, Minimax Alpha-Beta PathPlanner, and deadline-bounded UCB1 MCTSPlanner
│   ├── world.py                   # MazeEngine physics, Fog of War, ghosts, late-game ghost pressure, tax events, collisions
│   └── test_engine.py
├── market/
│   ├── __init__.py
│   ├── auctioneer.py              # Vickrey & Dutch auction state machine
│   ├── effects.py                 # Timed ActiveEffect lifecycle tracker
│   ├── inflation.py               # Dynamic liquidity inflation, reserve pricing, and progressive idle-liquidity tax
│   └── test_market.py
├── brain/
│   ├── __init__.py
│   ├── entropy.py                 # Shannon entropy, information gain, continuous discretization
│   ├── id3.py                     # ID3DecisionTree fitting, pruning, traces, SVG graph payload, ASCII/Mermaid/JSON export
│   ├── evolution.py               # Top-25% survivor selection, ROI relabeling, EvolutionPipeline
│   └── test_brain.py
├── telemetry/
│   ├── __init__.py
│   ├── analytics.py               # Gini index, item ROI, win-rate evolution PNG charts
│   ├── collector.py               # Bounded O(1) TelemetryCollector & JSONL exporter
│   ├── dashboard.py               # Thread-safe Flask + SSE + Canvas + SVG ID3 + Human API + JSONL Replay dashboard
│   ├── headless.py                # Decoupled HeadlessRunner & HeadlessBatchReport
│   └── test_telemetry.py
└── agents/
    ├── __init__.py                # VARIANT_CLASSES registry (variant_1..variant_5)
    ├── baseline_agent.py          # BaselineCyberAgent (ID3 + PathPlanner + bidding)
    ├── belief.py                  # BayesianBeliefTracker (Markov-diffused ghost & rival spatial beliefs)
    ├── auction_modeler.py         # OpponentAuctionModeler (public-signal liquidity & bid shading)
    ├── human_agent.py             # HumanControlledAgent (non-blocking HumanInputProtocol bridge)
    ├── variant_1.py               # AggressivePredatorAgent
    ├── variant_2.py               # EconomicSpeculatorAgent
    ├── variant_3.py               # InfoSabotageTacticianAgent
    ├── variant_4.py               # AdaptiveHybridAgent
    ├── variant_5_bayesian_mcts.py # BayesianMCTSAgent (v2.0 champion variant)
    ├── champion_v2_gen3.json      # v2.0 Gen-3 champion ID3 tree (survivor_gen3, default)
    ├── champion_gen3.json         # v1.0 Gen-3 champion ID3 tree (speculator_gen3, fallback)
    └── test_variants.py
```

---

## Installation & Usage

Requires **Python 3.11+**.

```bash
pip install -r requirements.txt
```

### CLI Reference (`python main.py --help`)

| Flag | Scope | Description |
| :--- | :--- | :--- |
| `--headless` | Mode (Default) | High-speed batch simulation with optional PNG analytics charts (`--charts-dir`). |
| `--visual` | Mode | Live match streamed via Flask SSE to the interactive Canvas + SVG ID3 dashboard. |
| `--human` | Interactive | Enables human-in-the-loop control of `pacman_0` in dashboard mode (`HumanControlledAgent`, WASD/Arrows + Quick Bid / Dutch Claim). |
| `--meta-balance` | Rebalancing | Enables v2.0 progressive idle-liquidity tax (`threshold=40.0`, `rate=0.12`, `max_rate=0.35`, `interval=5`) and late-game ghost pressure (`start=90`, `interval=8`). |
| `--agent-variant {baseline,variant_5}` | Policy | Selects `BaselineCyberAgent` (`baseline`, default) or `BayesianMCTSAgent` (`variant_5`). |
| `--record-replay <path>` | Replay Export | Records `ReplayMetadata` + `ReplayFrame` + `MatchSummary` JSONL output for `--visual`, `--human`, or `--headless`. |
| `--replay <path>` | Mode | Loads and validates a JSONL replay file (`load_replay_jsonl`), printing frame count and winner metadata. |
| `--serve` | Replay Server | Holds the Flask dashboard server open when combined with `--replay <path>` for interactive browser scrubbing. |
| `--evolve` | Mode | Multi-generation ID3 ROI evolution (`--generations`, `--matches-per-gen`, `--output-dir`). |
| `--tournament` | Mode | Evaluates agent profiles across matches (`--matches`, optional `--trees-dir`). |

### Common CLI Recipes

1. **Headless Batch Simulation (with v2.0 Meta Balance & `BayesianMCTSAgent`)**:
   ```bash
   python main.py --headless --matches 50 --seed 42 --max-turns 300
   python main.py --headless --meta-balance --agent-variant variant_5 --matches 25 --seed 100 --charts-dir outputs/charts
   ```

2. **Live Visual Dashboard & Human-in-the-Loop Mode**:
   ```bash
   python main.py --visual --meta-balance --agent-variant variant_5 --seed 42 --host 127.0.0.1 --port 5000 --tick-delay 0.15
   python main.py --human --meta-balance --seed 42 --host 127.0.0.1 --port 5000 --tick-delay 0.20 --record-replay outputs/human_match.jsonl
   ```
   Open `http://127.0.0.1:5000/` in your browser to control `pacman_0` (WASD/Arrows, Quick Bid, Dutch Claim), toggle the `Belief Heatmap` overlay, inspect the live SVG ID3 decision tree, and scrub frames.

3. **JSONL Replay Validation & Interactive Replay Server**:
   ```bash
   python main.py --replay outputs/human_match.jsonl
   python main.py --replay outputs/human_match.jsonl --serve --host 127.0.0.1 --port 5000
   ```

4. **Generational ID3 ROI Evolution**:
   ```bash
   python main.py --evolve --meta-balance --generations 3 --matches-per-gen 10 --seed 42 --output-dir outputs/evo
   ```

5. **Profile Evaluation Tournament**:
   ```bash
   python main.py --tournament --meta-balance --agent-variant variant_5 --matches 100 --seed 100
   python main.py --tournament --matches 50 --seed 42 --trees-dir outputs/evo
   ```

6. **Run Full Test Suite**:
   ```bash
   pytest -v
   ```
