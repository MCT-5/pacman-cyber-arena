"""End-to-end integration tests for Pacman Market Survival: Cyber-Arena."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

from agents import BaselineCyberAgent, BayesianMCTSAgent
from arena import CyberArena, bootstrap_default_trees, load_replay_file
from core.contracts import (
    AgentAction,
    AgentObservation,
    AgentProtocol,
    AuctionResult,
    BehaviorProfile,
    BeliefHeatmap,
    DecisionLogRecord,
    Direction,
    EventType,
    GameConfig,
    MatchSummary,
    Position,
    PublicAuctionState,
    PublicAuctionSummary,
    ReplayMetadata,
    TelemetryTick,
    compute_score,
    dumps_contract,
)
from engine import PathPlanner, parse_ascii_layout
from main import main
from telemetry import DashboardServer, TelemetryCollector


def test_full_four_agent_match_and_compute_score_compliance() -> None:
    """Run a complete 4-agent match and verify scoring, ranking, and AgentProtocol."""
    trees = bootstrap_default_trees(seed=42, generation=0)
    planner = PathPlanner()
    sample_agent = BaselineCyberAgent(
        agent_id="pacman_0",
        profile=BehaviorProfile.PREDATOR,
        brain=trees[BehaviorProfile.PREDATOR],
        planner=planner,
    )
    assert isinstance(sample_agent, AgentProtocol)
    assert sample_agent.agent_id == "pacman_0"
    assert sample_agent.profile is BehaviorProfile.PREDATOR
    for forbidden_attr in ("wallet", "lives", "position"):
        assert not hasattr(sample_agent, forbidden_attr)

    config = GameConfig(max_turns=60)
    arena = CyberArena(config=config, trees=trees)
    summary, logs = arena.run_match(
        match_id="integration_full_match",
        seed=7,
        generation=0,
        collect_decision_logs=True,
    )

    assert isinstance(summary, MatchSummary)
    assert summary.total_turns > 0
    assert len(summary.standings) == 4
    assert summary.winner_id == summary.standings[0].agent_id
    assert summary.top_quartile_agent_ids == (summary.standings[0].agent_id,)

    seen_profiles: set[BehaviorProfile] = set()
    for idx, standing in enumerate(summary.standings):
        assert standing.rank == idx + 1
        seen_profiles.add(standing.profile)
        expected_score = compute_score(
            standing.final_wallet,
            standing.turns_survived,
            standing.remaining_lives,
        )
        assert standing.final_score == expected_score
        assert standing.final_wallet >= 0.0

    assert seen_profiles == {
        BehaviorProfile.PREDATOR,
        BehaviorProfile.SPECULATOR,
        BehaviorProfile.SURVIVOR,
        BehaviorProfile.BALANCED,
    }
    assert len(logs) > 0
    assert all(isinstance(rec, DecisionLogRecord) for rec in logs)


def test_multi_turn_auctions_wallet_debit_and_anti_cheat_isolation() -> None:
    """Verify 45+ turns periodic auctions open, clear, debit wallets, and never leak AuctionResult."""
    captured_summaries: list[PublicAuctionSummary] = []
    captured_public_auctions: list[PublicAuctionState] = []

    class _SpyAgent(BaselineCyberAgent):
        def decide(self, observation: AgentObservation) -> AgentAction:
            assert isinstance(observation, AgentObservation)
            if observation.public_auction is not None:
                assert isinstance(observation.public_auction, PublicAuctionState)
                assert not hasattr(observation.public_auction, "bids")
                assert not hasattr(observation.public_auction, "second_price")
                captured_public_auctions.append(observation.public_auction)
            if observation.last_auction_summary is not None:
                assert isinstance(observation.last_auction_summary, PublicAuctionSummary)
                assert not isinstance(observation.last_auction_summary, AuctionResult)
                assert not hasattr(observation.last_auction_summary, "bids")
                assert not hasattr(observation.last_auction_summary, "second_price")
                captured_summaries.append(observation.last_auction_summary)
            return super().decide(observation)

    collector = TelemetryCollector(max_buffered_ticks=500)
    config = GameConfig(
        max_turns=65,
        auction_interval=30,
        initial_wallet=50.0,
    )
    arena = CyberArena(
        config=config,
        agent_factory=lambda aid, prof, tree, planner, cfg: _SpyAgent(
            aid, prof, tree, planner, cfg
        ),
        telemetry_sinks=(collector,),
    )
    summary, _ = arena.run_match(match_id="auction_anti_cheat", seed=11)

    assert summary.total_turns >= 45
    assert len(summary.auction_history) >= 1
    assert len(captured_public_auctions) >= 1
    assert len(captured_summaries) >= 1

    cleared_results = [r for r in summary.auction_history if r.winner_id is not None]
    assert len(cleared_results) >= 1

    total_won_by_standing = sum(s.auctions_won for s in summary.standings)
    total_spent_by_standing = sum(s.total_spent for s in summary.standings)
    assert total_won_by_standing == len(cleared_results)
    assert total_spent_by_standing > 0.0

    for tick in collector.get_ticks():
        for snap in tick.agents:
            assert snap.wallet >= 0.0
    for standing in summary.standings:
        assert standing.final_wallet >= 0.0


def test_telemetry_tick_completeness_and_dumps_contract_serialization() -> None:
    """Verify TelemetryTick contains id3_trace, planned_path, visible_tiles and serializes cleanly."""
    collector = TelemetryCollector(max_buffered_ticks=200)
    config = GameConfig(max_turns=25)
    arena = CyberArena(config=config, telemetry_sinks=(collector,))
    summary, logs = arena.run_match(
        match_id="telemetry_completeness",
        seed=3,
        collect_decision_logs=True,
    )

    ticks = collector.get_ticks()
    assert len(ticks) > 0

    first_tick = ticks[0]
    assert isinstance(first_tick, TelemetryTick)
    assert len(first_tick.agents) == 4
    assert len(first_tick.ghosts) > 0

    for snap in first_tick.agents:
        if snap.alive:
            assert snap.id3_trace is not None
            assert len(snap.visible_tiles) > 0
            assert isinstance(snap.planned_path, tuple)

    tick_json = dumps_contract(first_tick)
    parsed_tick = json.loads(tick_json)
    assert parsed_tick["match_id"] == "telemetry_completeness"
    assert len(parsed_tick["agents"]) == 4
    assert "id3_trace" in parsed_tick["agents"][0]
    assert "planned_path" in parsed_tick["agents"][0]
    assert "visible_tiles" in parsed_tick["agents"][0]

    summary_json = dumps_contract(summary)
    parsed_summary = json.loads(summary_json)
    assert parsed_summary["winner_id"] == summary.winner_id

    if logs:
        log_json = dumps_contract(logs[0])
        assert json.loads(log_json)["match_id"] == "telemetry_completeness"


def test_respawn_grace_shield_and_fog_of_war_radius_compliance() -> None:
    """Verify 3-turn respawn grace shield on collision and R=4 Fog of War radius."""
    corridor_ascii = "\n".join(
        [
            "%%%%%%%%%%%",
            "%PG.......%",
            "%%%%%.%%%%%",
            "%P...P...P%",
            "%%%%%%%%%%%",
        ]
    )
    layout = parse_ascii_layout(corridor_ascii, layout_name="shield_fog_test")
    collector = TelemetryCollector(max_buffered_ticks=100)
    config = GameConfig(
        max_turns=15,
        fog_radius=4,
        respawn_grace_turns=3,
        initial_lives=3,
    )

    observed_radii_ok = True

    class _CheckingAgent(BaselineCyberAgent):
        def decide(self, observation: AgentObservation) -> AgentAction:
            nonlocal observed_radii_ok
            pos = observation.self_state.position
            if not observation.sonar_active:
                assert observation.visibility_radius == 4
                for coin in observation.visible_coins:
                    if pos.manhattan_distance(coin) > 4:
                        observed_radii_ok = False
                for ghost in observation.visible_ghosts:
                    if pos.manhattan_distance(ghost.position) > 4:
                        observed_radii_ok = False
                for rival in observation.visible_agents:
                    if pos.manhattan_distance(rival.position) > 4:
                        observed_radii_ok = False
                for ev in observation.recent_events:
                    if ev.agent_id is not None and ev.agent_id != self.agent_id:
                        assert "lives" not in ev.metadata
                        assert "reward" not in ev.metadata
                        if "row" in ev.metadata and "col" in ev.metadata:
                            ev_pos = Position(int(ev.metadata["row"]), int(ev.metadata["col"]))
                            if pos.manhattan_distance(ev_pos) > 4:
                                observed_radii_ok = False

            # Force pacman_0 to step toward ghost on turn 0 to guarantee collision
            if self.agent_id == "pacman_0" and observation.turn <= 2:
                if Direction.EAST in observation.legal_directions:
                    action = super().decide(observation)
                    return AgentAction(
                        move=Direction.EAST,
                        bid=action.bid,
                        planned_path=(pos, pos.step(Direction.EAST)),
                        decision_class=action.decision_class,
                        id3_trace=action.id3_trace,
                        algorithm_used=action.algorithm_used,
                    )
            return super().decide(observation)

    arena = CyberArena(
        layout=layout,
        config=config,
        agent_factory=lambda aid, prof, tree, planner, cfg: _CheckingAgent(
            aid, prof, tree, planner, cfg
        ),
        telemetry_sinks=(collector,),
    )
    arena.run_match(match_id="shield_fog_match", seed=1)

    assert observed_radii_ok

    ticks = collector.get_ticks()
    # Verify Fog of War on visible_tiles in TelemetryTick
    for tick in ticks:
        for snap in tick.agents:
            if snap.alive and snap.sonar_turns == 0:
                for tile in snap.visible_tiles:
                    assert isinstance(tile, Position)
                    assert snap.position.manhattan_distance(tile) <= 4

    # Verify 3-turn grace shield activation upon respawn
    respawn_tick_idx: int | None = None
    for idx, tick in enumerate(ticks):
        for ev in tick.events:
            if ev.event_type is EventType.AGENT_RESPAWNED and ev.agent_id == "pacman_0":
                respawn_tick_idx = idx
                break
        if respawn_tick_idx is not None:
            break

    assert respawn_tick_idx is not None, "Expected pacman_0 to collide and respawn"
    p0_at_respawn = next(
        a for a in ticks[respawn_tick_idx].agents if a.agent_id == "pacman_0"
    )
    assert p0_at_respawn.grace_shield_turns == 3
    lives_after_respawn = p0_at_respawn.lives

    # On the subsequent ticks while grace_shield_turns > 0, pacman_0 cannot lose another life
    for offset in (1, 2):
        if respawn_tick_idx + offset < len(ticks):
            p0_next = next(
                a
                for a in ticks[respawn_tick_idx + offset].agents
                if a.agent_id == "pacman_0"
            )
            assert p0_next.grace_shield_turns == 3 - offset
            assert p0_next.lives == lives_after_respawn


def test_agents_ast_import_isolation_and_no_circular_imports() -> None:
    """Verify agents/ imports only core.contracts + stdlib and zero circular imports exist."""
    root = Path(__file__).resolve().parent
    agents_dir = root / "agents"
    stdlib_names = set(sys.stdlib_module_names)
    forbidden_lanes = {"engine", "market", "brain", "telemetry", "arena", "main"}

    for py_file in sorted(agents_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_lanes, (
                        f"{py_file.name} imports forbidden module {alias.name!r}"
                    )
                    assert top in stdlib_names or alias.name == "core.contracts" or top == "agents"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top = mod.split(".")[0]
                assert top not in forbidden_lanes, (
                    f"{py_file.name} imports from forbidden module {mod!r}"
                )
                assert (
                    mod == "core.contracts"
                    or top == "agents"
                    or top in stdlib_names
                ), f"{py_file.name} has disallowed import from {mod!r}"

    # Verify clean fresh-process import ordering across all modules (no circular imports)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import core.contracts, engine, market, brain, telemetry, "
                "agents, arena, main; print('OK')"
            ),
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout


def test_cli_smoke_headless_evolve_and_tournament(tmp_path: Path) -> None:
    """Verify main([...]) works cleanly for --headless, --evolve, and --tournament."""
    charts_dir = tmp_path / "charts"
    rc_headless = main(
        [
            "--headless",
            "--matches",
            "2",
            "--seed",
            "10",
            "--max-turns",
            "35",
            "--charts-dir",
            str(charts_dir),
        ]
    )
    assert rc_headless == 0
    assert (charts_dir / "win_rate_evolution.png").is_file()
    assert (charts_dir / "wealth_gini.png").is_file()
    assert (charts_dir / "item_roi.png").is_file()

    evo_dir = tmp_path / "evolution"
    rc_evolve = main(
        [
            "--evolve",
            "--generations",
            "2",
            "--matches-per-gen",
            "2",
            "--seed",
            "20",
            "--max-turns",
            "35",
            "--output-dir",
            str(evo_dir),
        ]
    )
    assert rc_evolve == 0
    assert (evo_dir / "trees").is_dir()
    assert len(list((evo_dir / "trees").glob("*.json"))) == 8
    assert (evo_dir / "win_rate_evolution.png").is_file()

    rc_tournament = main(
        [
            "--tournament",
            "--matches",
            "2",
            "--seed",
            "30",
            "--max-turns",
            "35",
            "--trees-dir",
            str(evo_dir),
        ]
    )
    assert rc_tournament == 0


def test_champion_gen3_default_wiring() -> None:
    """Verify both v1 and v2 Gen-3 champion trees load cleanly and v2 champion is wired as default."""
    from brain import ID3DecisionTree
    from arena import (
        DEFAULT_CHAMPION_TREE_PATH,
        DEFAULT_V1_CHAMPION_TREE_PATH,
        DEFAULT_V2_CHAMPION_TREE_PATH,
    )

    assert DEFAULT_V1_CHAMPION_TREE_PATH.is_file()
    assert DEFAULT_V2_CHAMPION_TREE_PATH.is_file()
    assert DEFAULT_CHAMPION_TREE_PATH == DEFAULT_V2_CHAMPION_TREE_PATH

    champion_v1 = ID3DecisionTree.load_json(DEFAULT_V1_CHAMPION_TREE_PATH)
    assert champion_v1.generation == 3

    champion = ID3DecisionTree.load_json(DEFAULT_CHAMPION_TREE_PATH)
    assert champion.generation == 3
    assert champion.tree_id == "survivor_gen3"

    arena = CyberArena(config=GameConfig(max_turns=15))
    for profile, tree in arena.trees.items():
        assert tree.generation == 3
        assert tree.tree_id == champion.tree_id

    summary, _ = arena.run_match(match_id="champion_default_check", seed=99)
    assert summary.total_turns > 0
    assert len(summary.standings) == 4


def test_bayesian_mcts_agent_end_to_end_and_belief_heatmap() -> None:
    """Verify BayesianMCTSAgent runs end-to-end with auto-injected MCTSPlanner and emits BeliefHeatmap."""
    collector = TelemetryCollector(max_buffered_ticks=200)
    created_agents: list[BayesianMCTSAgent] = []

    def _factory(aid: str, prof: BehaviorProfile, tree, planner, cfg):
        agent = BayesianMCTSAgent(aid, prof, tree, planner, cfg)
        created_agents.append(agent)
        return agent

    config = GameConfig(
        max_turns=30,
        mcts_simulations=24,
        mcts_rollout_depth=5,
    )
    arena = CyberArena(
        config=config,
        agent_factory=_factory,
        telemetry_sinks=(collector,),
    )
    summary, logs = arena.run_match(
        match_id="bayesian_mcts_e2e",
        seed=17,
        collect_decision_logs=True,
    )

    assert len(created_agents) == 4
    assert all(agent.mcts_planner is not None for agent in created_agents)
    assert summary.total_turns > 0
    assert len(summary.standings) == 4
    assert len(logs) > 0

    ticks = collector.get_ticks()
    assert len(ticks) > 0
    saw_heatmap = False
    for snap in ticks[-1].agents:
        if snap.belief_heatmap is not None:
            saw_heatmap = True
            assert isinstance(snap.belief_heatmap, BeliefHeatmap)
            assert snap.belief_heatmap.entropy >= 0.0
    assert saw_heatmap

    # Verify JSON serialization includes belief_heatmap
    parsed_tick = json.loads(dumps_contract(ticks[0]))
    assert "belief_heatmap" in parsed_tick["agents"][0]
    assert parsed_tick["agents"][0]["belief_heatmap"] is not None


def test_progressive_liquidity_tax_and_event_privacy() -> None:
    """Verify progressive idle-liquidity tax debits wallets, emits telemetry events, and preserves FoV privacy."""
    collector = TelemetryCollector(max_buffered_ticks=200)
    privacy_violations: list[str] = []

    class _TaxPrivacySpy(BaselineCyberAgent):
        def decide(self, observation: AgentObservation) -> AgentAction:
            for ev in observation.recent_events:
                if ev.event_type is EventType.LIQUIDITY_TAX_APPLIED and ev.agent_id != self.agent_id:
                    privacy_violations.append(f"{self.agent_id} saw tax event for {ev.agent_id}")
            return super().decide(observation)

    config = GameConfig(
        max_turns=25,
        initial_wallet=120.0,
        liquidity_tax_threshold=70.0,
        liquidity_tax_rate=0.05,
        liquidity_tax_max_rate=0.25,
        liquidity_tax_interval=5,
        ghost_pressure_start_turn=10,
        ghost_pressure_interval=5,
    )
    arena = CyberArena(
        config=config,
        agent_factory=lambda aid, prof, tree, planner, cfg: _TaxPrivacySpy(
            aid, prof, tree, planner, cfg
        ),
        telemetry_sinks=(collector,),
    )
    summary, _ = arena.run_match(match_id="tax_privacy_e2e", seed=23)

    assert summary.total_turns > 0
    assert not privacy_violations

    tax_events = [
        ev
        for tick in collector.get_ticks()
        for ev in tick.events
        if ev.event_type is EventType.LIQUIDITY_TAX_APPLIED
    ]
    assert len(tax_events) > 0
    for ev in tax_events:
        assert ev.agent_id is not None
        assert float(ev.metadata["tax_amount"]) > 0.0


def test_human_controlled_agent_and_live_tree_topologies() -> None:
    """Verify HumanControlledAgent wiring and live ID3 TreeVisualPayload push to DashboardServer."""
    dashboard = DashboardServer()
    layout_ascii = "\n".join(
        [
            "%%%%%%%%%",
            "%P..C..P%",
            "%.......%",
            "%P..G..P%",
            "%%%%%%%%%",
        ]
    )
    layout = parse_ascii_layout(layout_ascii, layout_name="human_tree_test")
    # Queue an explicit EAST move for pacman_0 before match starts
    dashboard.submit_move(Direction.EAST, agent_id="pacman_0", turn=0)

    config = GameConfig(max_turns=8)
    arena = CyberArena(
        layout=layout,
        config=config,
        telemetry_sinks=(dashboard,),
    )
    summary, _ = arena.run_match(
        match_id="human_tree_e2e",
        seed=5,
        human_input=dashboard,
        human_agent_id="pacman_0",
    )

    assert summary.total_turns > 0
    topologies = dashboard.get_tree_topologies()
    assert "pacman_0" in topologies
    assert len(topologies) == 4
    p0_tree = topologies["pacman_0"]
    assert p0_tree["node_count"] > 0
    assert len(p0_tree["nodes"]) == p0_tree["node_count"]
    assert len(p0_tree["active_node_ids"]) >= 1

    client = dashboard.create_app().test_client()
    resp_trees = client.get("/api/trees")
    assert resp_trees.status_code == 200
    trees_json = resp_trees.get_json()
    assert "pacman_0" in trees_json["trees"]

    resp_state = client.get("/api/state")
    assert resp_state.status_code == 200
    state_json = resp_state.get_json()
    assert state_json["match_id"] == "human_tree_e2e"
    assert state_json["tick"] is not None
    # pacman_0 started at (1, 1) and moved EAST at turn 0 (and persisted EAST when legal)
    p0_snap = next(a for a in state_json["tick"]["agents"] if a["agent_id"] == "pacman_0")
    assert p0_snap["position"]["col"] > 1


def test_replay_recording_loading_and_v2_cli_smoke(tmp_path: Path) -> None:
    """Verify v2.0 CLI flags (--meta-balance, --agent-variant variant_5, --record-replay, --replay)."""
    replay_path = tmp_path / "replays" / "match_v2.jsonl"

    rc_headless = main(
        [
            "--headless",
            "--matches",
            "2",
            "--seed",
            "15",
            "--max-turns",
            "30",
            "--meta-balance",
            "--agent-variant",
            "variant_5",
            "--record-replay",
            str(replay_path),
        ]
    )
    assert rc_headless == 0
    assert replay_path.is_file()

    lines = [line for line in replay_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 4  # header + >=2 frames + summary
    header = json.loads(lines[0])
    assert header["schema_version"] == "2.0"
    assert header["total_frames"] >= 1
    last_frame = json.loads(lines[-2])
    assert last_frame["is_terminal"] is True
    trailer = json.loads(lines[-1])
    assert "winner_id" in trailer and "standings" in trailer

    rc_tournament = main(
        [
            "--tournament",
            "--matches",
            "2",
            "--seed",
            "25",
            "--max-turns",
            "30",
            "--agent-variant",
            "variant_5",
        ]
    )
    assert rc_tournament == 0

    rc_replay = main(["--replay", str(replay_path)])
    assert rc_replay == 0

    dashboard = DashboardServer()
    meta = load_replay_file(replay_path, dashboard)
    assert isinstance(meta, ReplayMetadata)
    assert meta.total_frames == header["total_frames"]
    assert dashboard.get_replay_meta()["loaded"] is True

    client = dashboard.create_app().test_client()
    assert client.get("/api/replay/meta").status_code == 200
    assert client.get("/api/replay/frame/0").status_code == 200

    # Missing & empty replay files return clean non-zero CLI exit code instead of raising
    missing_rc = main(["--replay", str(tmp_path / "does_not_exist.jsonl")])
    assert missing_rc == 2
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    empty_rc = main(["--replay", str(empty_file)])
    assert empty_rc == 2
