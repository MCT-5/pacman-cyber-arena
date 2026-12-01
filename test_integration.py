"""End-to-end integration tests for Pacman Market Survival: Cyber-Arena."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

from agents import BaselineCyberAgent
from arena import CyberArena, bootstrap_default_trees
from core.contracts import (
    AgentAction,
    AgentObservation,
    AgentProtocol,
    AuctionResult,
    BehaviorProfile,
    DecisionLogRecord,
    Direction,
    EventType,
    GameConfig,
    MatchSummary,
    Position,
    PublicAuctionState,
    PublicAuctionSummary,
    TelemetryTick,
    compute_score,
    dumps_contract,
)
from engine import PathPlanner, parse_ascii_layout
from main import main
from telemetry import TelemetryCollector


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
    """Verify agents/champion_gen3.json loads cleanly and is wired as CyberArena default."""
    from brain import ID3DecisionTree
    from arena import DEFAULT_CHAMPION_TREE_PATH

    assert DEFAULT_CHAMPION_TREE_PATH.is_file()
    champion = ID3DecisionTree.load_json(DEFAULT_CHAMPION_TREE_PATH)
    assert champion.generation == 3

    arena = CyberArena(config=GameConfig(max_turns=15))
    for profile, tree in arena.trees.items():
        assert tree.generation == 3
        assert tree.tree_id == champion.tree_id

    summary, _ = arena.run_match(match_id="champion_default_check", seed=99)
    assert summary.total_turns > 0
    assert len(summary.standings) == 4
