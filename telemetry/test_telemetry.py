"""Unit and isolation tests for Lane 4 (`telemetry/`)."""

from __future__ import annotations

import ast
import gc
import io
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from core.contracts import (
    AgentMatchStanding,
    AgentTelemetrySnapshot,
    AuctionOrderBook,
    AuctionResult,
    AuctionStatus,
    AuctionType,
    BehaviorProfile,
    BeliefHeatmap,
    Bid,
    DecisionClass,
    DecisionLogRecord,
    DecisionStepTrace,
    Direction,
    EventType,
    FeatureVector,
    FogUncertaintyBucket,
    GameConfig,
    GameEvent,
    GhostDistanceBucket,
    GhostMode,
    GhostTelemetrySnapshot,
    HumanCommand,
    HumanInputProtocol,
    ID3DecisionTrace,
    ItemCategory,
    ItemType,
    LifeStatusBucket,
    MatchSummary,
    Position,
    ReplayFrame,
    ReplayMetadata,
    StaticMazeLayout,
    TelemetrySinkProtocol,
    TelemetryTick,
    TreeVisualEdge,
    TreeVisualNode,
    TreeVisualPayload,
    WealthTierBucket,
    dumps_contract,
    to_json_dict,
)
from telemetry import (
    AnalyticsEngine,
    DashboardServer,
    HeadlessBatchReport,
    HeadlessRunner,
    TelemetryCollector,
    compute_gini_index,
    compute_item_roi,
    compute_win_rates_by_generation,
)
from telemetry.dashboard import _serialize_tick_fast


def _sample_layout() -> StaticMazeLayout:
    walls = (
        (True, True, True, True, True),
        (True, False, False, False, True),
        (True, False, True, False, True),
        (True, False, False, False, True),
        (True, True, True, True, True),
    )
    return StaticMazeLayout(
        width=5,
        height=5,
        walls=walls,
        spawn_points=(Position(1, 1), Position(3, 3)),
        ghost_spawns=(Position(1, 3),),
        layout_name="test_arena",
        initial_coins=frozenset({Position(1, 2), Position(3, 1)}),
    )


def _sample_trace(profile: BehaviorProfile = BehaviorProfile.PREDATOR) -> ID3DecisionTrace:
    features = FeatureVector(
        ghost_distance=GhostDistanceBucket.NEAR,
        life_status=LifeStatusBucket.HEALTHY,
        wealth_tier=WealthTierBucket.RICH,
        auction_item_type=ItemCategory.OFFENSIVE,
        fog_uncertainty=FogUncertaintyBucket.LOW,
    )
    steps = (
        DecisionStepTrace(
            node_id=0,
            attribute="ghost_distance",
            observed_value="NEAR",
            branch_taken="NEAR",
            entropy=0.95,
            samples=40,
            info_gain=0.41,
            operator="==",
            split_value="NEAR",
        ),
        DecisionStepTrace(
            node_id=2,
            attribute="wealth_tier",
            observed_value="RICH",
            branch_taken="RICH",
            entropy=0.42,
            samples=18,
            info_gain=0.31,
            operator="==",
            split_value="RICH",
        ),
    )
    return ID3DecisionTrace(
        tree_id="tree_pred_g0",
        generation=0,
        profile=profile,
        features=features,
        steps=steps,
        predicted_class=DecisionClass.AGGRESSIVE_BID,
        confidence=0.91,
        leaf_distribution={"AGGRESSIVE_BID": 16, "HUNT_POWER": 2},
    )


def _sample_tick(match_id: str = "m1", turn: int = 1) -> TelemetryTick:
    agent1 = AgentTelemetrySnapshot(
        agent_id="agent_0",
        profile=BehaviorProfile.PREDATOR,
        position=Position(1, 1),
        alive=True,
        wallet=45.0,
        lives=3,
        turns_survived=turn,
        score=75.3,
        grace_shield_turns=0,
        power_pellet_turns=5,
        sonar_turns=0,
        emp_turns=0,
        move=Direction.EAST,
        planned_path=(Position(1, 1), Position(1, 2), Position(1, 3)),
        decision_class=DecisionClass.AGGRESSIVE_BID,
        id3_trace=_sample_trace(BehaviorProfile.PREDATOR),
        explored_count=6,
        visible_tiles=frozenset({Position(1, 1), Position(1, 2), Position(2, 1)}),
    )
    agent2 = AgentTelemetrySnapshot(
        agent_id="agent_1",
        profile=BehaviorProfile.SURVIVOR,
        position=Position(3, 3),
        alive=True,
        wallet=30.0,
        lives=2,
        turns_survived=turn,
        score=50.3,
        grace_shield_turns=2,
        power_pellet_turns=0,
        sonar_turns=0,
        emp_turns=0,
        move=Direction.WEST,
        planned_path=(Position(3, 3), Position(3, 2)),
        decision_class=DecisionClass.EXPLORE_ASTAR,
        id3_trace=None,
        explored_count=4,
        visible_tiles=frozenset({Position(3, 3), Position(3, 2)}),
    )
    ghost = GhostTelemetrySnapshot(
        ghost_id="ghost_0",
        position=Position(1, 3),
        mode=GhostMode.BRIBED,
        frightened=False,
        bribed_target_id="agent_1",
        bribe_path=(Position(1, 3), Position(2, 3), Position(3, 3)),
    )
    bid = Bid(agent_id="agent_0", auction_id="auc_1", amount=25.0)
    result = AuctionResult(
        auction_id="auc_1",
        auction_type=AuctionType.VICKREY,
        item_type=ItemType.POWER_PELLET,
        winner_id="agent_0",
        clearing_price=18.0,
        winning_bid=25.0,
        second_price=18.0,
        all_bids_count=2,
        resolved_turn=turn,
        bids=(bid,),
    )
    order_book = AuctionOrderBook(
        auction_id="auc_1",
        auction_type=AuctionType.VICKREY,
        item_type=ItemType.POWER_PELLET,
        reserve_price=15.0,
        current_price=25.0,
        status=AuctionStatus.CLEARED,
        bids=(bid,),
        result=result,
    )
    return TelemetryTick(
        match_id=match_id,
        turn=turn,
        total_money_supply=75.0,
        remaining_coins=2,
        agents=(agent1, agent2),
        ghosts=(ghost,),
        auction_order_book=order_book,
    )


def _sample_summary(
    match_id: str = "m1",
    generation: int = 0,
    seed: int = 0,
    winner_profile: BehaviorProfile = BehaviorProfile.PREDATOR,
    winner_score: float = 120.0,
    wallets: tuple[float, float] = (80.0, 20.0),
) -> MatchSummary:
    s1 = AgentMatchStanding(
        rank=1,
        agent_id="agent_0",
        profile=winner_profile,
        final_wallet=wallets[0],
        turns_survived=50,
        remaining_lives=3,
        final_score=winner_score,
        coins_collected=10,
    )
    s2 = AgentMatchStanding(
        rank=2,
        agent_id="agent_1",
        profile=BehaviorProfile.SURVIVOR,
        final_wallet=wallets[1],
        turns_survived=40,
        remaining_lives=1,
        final_score=50.0,
        coins_collected=4,
    )
    return MatchSummary(
        match_id=match_id,
        generation=generation,
        seed=seed,
        layout_name="test_arena",
        total_turns=50,
        winner_id="agent_0",
        top_quartile_agent_ids=("agent_0",),
        standings=(s1, s2),
    )


def test_protocol_conformance() -> None:
    assert isinstance(TelemetryCollector(), TelemetrySinkProtocol)
    server = DashboardServer()
    assert isinstance(server, TelemetrySinkProtocol)
    assert isinstance(server, HumanInputProtocol)


def test_telemetry_collector_ring_buffer_and_jsonl(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        TelemetryCollector(max_buffered_ticks=-1)
    with pytest.raises(TypeError):
        TelemetryCollector(max_buffered_ticks=True)

    collector = TelemetryCollector(max_buffered_ticks=3)
    layout = _sample_layout()
    config = GameConfig()
    collector.on_match_start("match_01", layout, config)

    for turn in range(5):
        collector.on_tick(_sample_tick("match_01", turn))

    ticks = collector.get_ticks()
    assert len(ticks) == 3
    assert [t.turn for t in ticks] == [2, 3, 4]
    assert collector.total_ticks_seen == 5
    assert collector.current_match_id == "match_01"
    assert collector.layout == layout
    assert collector.config == config

    summary = _sample_summary("match_01")
    collector.on_match_end(summary)
    assert collector.get_summaries() == [summary]

    jsonl_path = tmp_path / "nested" / "telemetry.jsonl"
    out = collector.export_jsonl(jsonl_path)
    assert out == jsonl_path
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4  # 3 buffered ticks + 1 summary
    parsed = [json.loads(line) for line in lines]
    assert [p["turn"] for p in parsed[:3]] == [2, 3, 4]
    assert parsed[3]["winner_id"] == "agent_0"

    collector.clear()
    assert collector.get_ticks() == []
    assert collector.get_summaries() == []
    assert collector.total_ticks_seen == 0


def test_headless_runner_batch_and_generations() -> None:
    seen_calls: list[tuple[int, int]] = []
    layout = _sample_layout()
    config = GameConfig()

    def fake_match(seed: int, generation: int, sink: TelemetrySinkProtocol) -> MatchSummary:
        seen_calls.append((seed, generation))
        match_id = f"g{generation}_s{seed}"
        sink.on_match_start(match_id, layout, config)
        sink.on_tick(_sample_tick(match_id, 1))
        profile = (
            BehaviorProfile.PREDATOR if seed % 2 == 0 else BehaviorProfile.SPECULATOR
        )
        score = 100.0 + seed
        summary = _sample_summary(
            match_id=match_id,
            generation=generation,
            seed=seed,
            winner_profile=profile,
            winner_score=score,
        )
        sink.on_match_end(summary)
        return summary

    runner = HeadlessRunner(fake_match)

    empty_report = runner.run_batch(0)
    assert isinstance(empty_report, HeadlessBatchReport)
    assert empty_report.total_matches == 0
    assert empty_report.matches_per_sec == 0.0

    report = runner.run_batch(num_matches=4, base_seed=10, generation=2, collect_ticks=False)
    assert report.total_matches == 4
    assert report.elapsed_seconds > 0.0
    assert report.matches_per_sec > 0.0
    assert report.mean_winner_score == pytest.approx(111.5)
    assert report.win_counts_by_profile[BehaviorProfile.PREDATOR] == 2
    assert report.win_counts_by_profile[BehaviorProfile.SPECULATOR] == 2
    assert runner.last_collector is None
    assert seen_calls == [(10, 2), (11, 2), (12, 2), (13, 2)]

    report_with_ticks = runner.run_batch(num_matches=2, base_seed=0, generation=0, collect_ticks=True)
    assert report_with_ticks.total_matches == 2
    assert runner.last_collector is not None
    assert len(runner.last_collector.get_ticks()) == 2
    assert len(runner.last_collector.get_summaries()) == 2

    gen_hooks: list[int] = []
    gen_reports = runner.run_generations(
        num_generations=3,
        matches_per_generation=2,
        base_seed=100,
        start_generation=1,
        on_generation_end=lambda gen, _rep: gen_hooks.append(gen),
    )
    assert len(gen_reports) == 3
    assert gen_hooks == [1, 2, 3]
    assert gen_reports[0].summaries[0].seed == 100
    assert gen_reports[2].summaries[1].seed == 105


def test_compute_gini_index() -> None:
    assert compute_gini_index([]) == 0.0
    assert compute_gini_index([0.0, 0.0, 0.0]) == 0.0
    assert compute_gini_index([50.0]) == 0.0
    assert compute_gini_index([25.0, 25.0, 25.0, 25.0]) == pytest.approx(0.0)
    assert compute_gini_index([0.0, 0.0, 0.0, 100.0]) == pytest.approx(0.75)

    general = compute_gini_index([10.0, 20.0, 30.0, 40.0])
    assert 0.0 < general < 1.0
    assert general == pytest.approx(0.25)

    with pytest.raises(ValueError):
        compute_gini_index([-1.0, 10.0])


def test_compute_item_roi_and_win_rates() -> None:
    fv = _sample_trace().features
    records = [
        DecisionLogRecord(
            match_id="m1",
            generation=0,
            turn=1,
            agent_id="a0",
            profile=BehaviorProfile.PREDATOR,
            features=fv,
            original_decision=DecisionClass.AGGRESSIVE_BID,
            adjusted_decision=DecisionClass.AGGRESSIVE_BID,
            was_relabeled=False,
            pre_score=20.0,
            post_score=40.0,
            realized_roi=1.5,
            item_type=ItemType.POWER_PELLET,
            clearing_price=15.0,
        ),
        DecisionLogRecord(
            match_id="m1",
            generation=0,
            turn=2,
            agent_id="a1",
            profile=BehaviorProfile.SPECULATOR,
            features=fv,
            original_decision=DecisionClass.CONSERVATIVE_BID,
            adjusted_decision=DecisionClass.CONSERVATIVE_BID,
            was_relabeled=False,
            pre_score=30.0,
            post_score=35.0,
            realized_roi=0.5,
            item_type=ItemType.POWER_PELLET,
            clearing_price=10.0,
        ),
        DecisionLogRecord(
            match_id="m1",
            generation=0,
            turn=3,
            agent_id="a0",
            profile=BehaviorProfile.PREDATOR,
            features=fv,
            original_decision=DecisionClass.EXPLORE_ASTAR,
            adjusted_decision=DecisionClass.EXPLORE_ASTAR,
            was_relabeled=False,
            pre_score=40.0,
            post_score=42.0,
            realized_roi=0.0,
            item_type=None,
        ),
        DecisionLogRecord(
            match_id="m1",
            generation=0,
            turn=4,
            agent_id="a1",
            profile=BehaviorProfile.SURVIVOR,
            features=fv,
            original_decision=DecisionClass.CONSERVATIVE_BID,
            adjusted_decision=DecisionClass.CONSERVATIVE_BID,
            was_relabeled=False,
            pre_score=10.0,
            post_score=5.0,
            realized_roi=-0.4,
            item_type=ItemType.SONAR_RADAR,
            clearing_price=20.0,
        ),
    ]

    assert compute_item_roi([]) == {}
    roi = compute_item_roi(records)
    assert roi[ItemType.POWER_PELLET] == pytest.approx(1.0)
    assert roi[ItemType.SONAR_RADAR] == pytest.approx(-0.4)
    assert len(roi) == 2

    assert compute_win_rates_by_generation([]) == {}
    summaries = [
        _sample_summary("m1", generation=0, seed=1, winner_profile=BehaviorProfile.PREDATOR),
        _sample_summary("m2", generation=0, seed=2, winner_profile=BehaviorProfile.SURVIVOR),
        _sample_summary("m3", generation=1, seed=3, winner_profile=BehaviorProfile.SPECULATOR),
    ]
    win_rates = compute_win_rates_by_generation(summaries)
    assert win_rates[0][BehaviorProfile.PREDATOR] == pytest.approx(0.5)
    assert win_rates[0][BehaviorProfile.SURVIVOR] == pytest.approx(0.5)
    assert win_rates[0][BehaviorProfile.SPECULATOR] == pytest.approx(0.0)
    assert win_rates[1][BehaviorProfile.SPECULATOR] == pytest.approx(1.0)


def test_analytics_engine_generates_pngs(tmp_path: Path) -> None:
    engine = AnalyticsEngine(dpi=80)
    fv = _sample_trace().features
    summaries = [
        _sample_summary("m1", generation=0, seed=1, winner_profile=BehaviorProfile.PREDATOR, wallets=(90.0, 10.0)),
        _sample_summary("m2", generation=1, seed=2, winner_profile=BehaviorProfile.SPECULATOR, wallets=(60.0, 40.0)),
    ]
    records = [
        DecisionLogRecord(
            match_id="m1",
            generation=0,
            turn=1,
            agent_id="agent_0",
            profile=BehaviorProfile.PREDATOR,
            features=fv,
            original_decision=DecisionClass.AGGRESSIVE_BID,
            adjusted_decision=DecisionClass.AGGRESSIVE_BID,
            was_relabeled=False,
            pre_score=10.0,
            post_score=25.0,
            realized_roi=1.25,
            item_type=ItemType.GHOST_BRIBE,
            clearing_price=12.0,
        )
    ]

    charts = engine.generate_all_charts(summaries, records, tmp_path / "charts")
    assert set(charts.keys()) == {"win_rate_evolution", "wealth_gini", "item_roi"}
    for path in charts.values():
        assert path.exists()
        raw = path.read_bytes()
        assert len(raw) > 500
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")

    # Also verify empty inputs do not crash and still emit valid PNGs
    empty_charts = engine.generate_all_charts([], [], tmp_path / "empty_charts", gini_series=[])
    for path in empty_charts.values():
        assert path.exists()
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_dashboard_server_endpoints() -> None:
    server = DashboardServer()
    app = server.create_app()
    client = app.test_client()

    # Empty stream with once=1 must not block
    res_empty_stream = client.get("/api/stream?once=1")
    assert res_empty_stream.status_code == 200
    assert res_empty_stream.mimetype == "text/event-stream"
    assert b"data: null" in res_empty_stream.data

    # HTML index page checks
    res_index = client.get("/")
    assert res_index.status_code == 200
    html_text = res_index.get_data(as_text=True)
    assert "arena-canvas" in html_text
    assert "Auction Order Book" in html_text
    assert "ID3 Decision Tree Trace" in html_text
    assert "Fog Focus" in html_text

    # Push simulated match lifecycle events
    layout = _sample_layout()
    config = GameConfig()
    tick = _sample_tick("dash_m1", turn=7)
    summary = _sample_summary("dash_m1")

    server.on_match_start("dash_m1", layout, config)
    server.on_tick(tick)
    server.on_match_end(summary)

    # /api/state verification
    res_state = client.get("/api/state")
    assert res_state.status_code == 200
    state_json = res_state.get_json()
    assert state_json["match_id"] == "dash_m1"
    assert state_json["layout"]["layout_name"] == "test_arena"
    assert state_json["tick"]["turn"] == 7
    assert state_json["tick"]["auction_order_book"]["item_type"] == "POWER_PELLET"
    assert state_json["tick"]["agents"][0]["id3_trace"]["steps"][0]["attribute"] == "ghost_distance"
    assert state_json["summary"]["winner_id"] == "agent_0"

    # /api/stream?once=1 verification
    res_stream = client.get("/api/stream?once=1")
    assert res_stream.status_code == 200
    assert res_stream.mimetype == "text/event-stream"
    stream_lines = [line for line in res_stream.get_data(as_text=True).splitlines() if line.startswith("data: ")]
    assert len(stream_lines) == 1
    stream_payload = json.loads(stream_lines[0].removeprefix("data: "))
    assert stream_payload["match_id"] == "dash_m1"
    assert stream_payload["turn"] == 7

    # /api/stream?max_events=1 verification
    res_bounded = client.get("/api/stream?max_events=1")
    assert res_bounded.status_code == 200
    assert b"data: " in res_bounded.data

    # /api/control verification
    res_pause = client.post("/api/control", json={"action": "pause"})
    assert res_pause.status_code == 200
    assert res_pause.get_json()["controls"]["paused"] is True
    assert server.is_paused is True

    res_resume = client.post("/api/control", json={"action": "resume"})
    assert res_resume.status_code == 200
    assert server.is_paused is False

    res_speed = client.post("/api/control", json={"action": "speed", "value": 4.0})
    assert res_speed.status_code == 200
    assert server.playback_speed == pytest.approx(4.0)

    res_focus = client.post("/api/control", json={"action": "focus", "value": "agent_0"})
    assert res_focus.status_code == 200
    assert server.focus_agent_id == "agent_0"

    res_unfocus = client.post("/api/control", json={"action": "focus", "value": "all"})
    assert res_unfocus.status_code == 200
    assert server.focus_agent_id is None

    # Invalid controls return 400
    assert client.post("/api/control", json={"action": "unknown"}).status_code == 400
    assert client.post("/api/control", json={"action": "speed", "value": -2}).status_code == 400
    assert client.post("/api/control", data="not-json", content_type="text/plain").status_code == 400


def _sample_tree_payload(profile: BehaviorProfile = BehaviorProfile.PREDATOR) -> TreeVisualPayload:
    nodes = (
        TreeVisualNode(
            node_id=0,
            is_leaf=False,
            depth=0,
            samples=40,
            entropy=0.95,
            info_gain=0.41,
            split_attribute="ghost_distance",
            majority_class=DecisionClass.AGGRESSIVE_BID,
            label="ghost_distance",
            active=True,
        ),
        TreeVisualNode(
            node_id=1,
            is_leaf=True,
            depth=1,
            samples=22,
            entropy=0.0,
            split_attribute=None,
            majority_class=DecisionClass.FLEE_MINIMAX,
            prediction=DecisionClass.FLEE_MINIMAX,
            label="FLEE_MINIMAX",
            parent_id=0,
            edge_label="CRITICAL",
            active=False,
        ),
        TreeVisualNode(
            node_id=2,
            is_leaf=True,
            depth=1,
            samples=18,
            entropy=0.42,
            split_attribute=None,
            majority_class=DecisionClass.AGGRESSIVE_BID,
            prediction=DecisionClass.AGGRESSIVE_BID,
            label="AGGRESSIVE_BID",
            parent_id=0,
            edge_label="NEAR",
            active=True,
        ),
    )
    edges = (
        TreeVisualEdge(source_id=0, target_id=1, branch_label="CRITICAL", samples=22, active=False),
        TreeVisualEdge(source_id=0, target_id=2, branch_label="NEAR", samples=18, active=True),
    )
    return TreeVisualPayload(
        tree_id="tree_pred_g0",
        generation=0,
        profile=profile,
        nodes=nodes,
        edges=edges,
        active_node_ids=(0, 2),
        active_edge_keys=("0->2",),
        root_id=0,
        predicted_class=DecisionClass.AGGRESSIVE_BID,
        confidence=0.91,
        agent_id="agent_0",
        turn=7,
    )


def test_dashboard_human_input_bridge_and_endpoints() -> None:
    server = DashboardServer()
    assert isinstance(server, HumanInputProtocol)
    assert server.poll_command("pacman_0") is None

    app = server.create_app()
    client = app.test_client()

    # Valid move + bid coalescing in same tick
    res_move = client.post(
        "/api/human/move",
        json={"direction": "NORTH", "agent_id": "pacman_0", "turn": 3},
    )
    assert res_move.status_code == 200
    assert res_move.get_json()["command"]["move"] == "NORTH"

    res_bid = client.post(
        "/api/human/bid",
        json={
            "amount": 27.5,
            "accept_dutch": True,
            "auction_id": "auc_9",
            "agent_id": "pacman_0",
            "turn": 3,
        },
    )
    assert res_bid.status_code == 200
    assert res_bid.get_json()["command"]["bid_amount"] == pytest.approx(27.5)
    assert res_bid.get_json()["command"]["accept_dutch"] is True

    # Separate agent remains isolated
    res_other = client.post("/api/human/move", json={"direction": "EAST", "agent_id": "pacman_1"})
    assert res_other.status_code == 200

    polled = server.poll_command("pacman_0")
    assert isinstance(polled, HumanCommand)
    assert polled.agent_id == "pacman_0"
    assert polled.move is Direction.NORTH
    assert polled.bid_amount == pytest.approx(27.5)
    assert polled.accept_dutch is True
    assert polled.auction_id == "auc_9"
    assert polled.issued_at_turn == 3
    assert polled.seq >= 2
    assert server.poll_command("pacman_0") is None

    polled_other = server.poll_command("pacman_1")
    assert polled_other is not None
    assert polled_other.move is Direction.EAST
    assert polled_other.bid_amount is None

    # Also test bid-then-move coalescing via direct protocol calls
    server.submit_bid(15.0, accept_dutch=False, auction_id="auc_10", agent_id="pacman_0", turn=4)
    server.submit_move(Direction.STOP, agent_id="pacman_0", turn=4)
    merged = server.poll_command("pacman_0")
    assert merged is not None
    assert merged.move is Direction.STOP
    assert merged.bid_amount == pytest.approx(15.0)
    assert merged.auction_id == "auc_10"

    # Strict validation rejects bad moves with 400
    for bad_move in [
        {},
        {"direction": "UP"},
        {"direction": True},
        {"direction": 123},
        {"direction": "NORTH", "agent_id": ""},
        {"direction": "NORTH", "agent_id": "   "},
        {"direction": "NORTH", "agent_id": True},
        {"direction": "NORTH", "agent_id": 42},
        {"direction": "NORTH", "turn": True},
        {"direction": "NORTH", "turn": -1},
    ]:
        resp = client.post("/api/human/move", json=bad_move)
        assert resp.status_code == 400, f"Expected 400 for {bad_move!r}"

    assert client.post("/api/human/move", data="not-json", content_type="text/plain").status_code == 400

    # Strict validation rejects bad bids with 400 (including NaN, Inf, negative, bool)
    for bad_bid in [
        {},
        {"amount": -5.0},
        {"amount": True},
        {"amount": "20"},
        {"amount": 10.0, "accept_dutch": "yes"},
        {"amount": 10.0, "agent_id": ""},
        {"amount": 10.0, "agent_id": 99},
        {"amount": 10.0, "turn": -2},
        {"amount": 10.0, "turn": False},
    ]:
        resp = client.post("/api/human/bid", json=bad_bid)
        assert resp.status_code == 400, f"Expected 400 for {bad_bid!r}"

    assert (
        client.post(
            "/api/human/bid",
            data='{"amount": NaN}',
            content_type="application/json",
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/human/bid",
            data='{"amount": Infinity}',
            content_type="application/json",
        ).status_code
        == 400
    )
    assert client.post("/api/human/bid", data="{bad", content_type="application/json").status_code == 400


def test_dashboard_trees_and_belief_heatmap() -> None:
    server = DashboardServer()
    app = server.create_app()
    client = app.test_client()

    tree_payload = _sample_tree_payload(BehaviorProfile.PREDATOR)
    server.set_tree_topologies({BehaviorProfile.PREDATOR: tree_payload})

    res_trees = client.get("/api/trees")
    assert res_trees.status_code == 200
    trees_data = res_trees.get_json()
    assert "PREDATOR" in trees_data["trees"]
    assert trees_data["trees"]["PREDATOR"]["tree_id"] == "tree_pred_g0"
    assert trees_data["trees"]["PREDATOR"]["active_node_ids"] == [0, 2]

    # Push a tick containing a BeliefHeatmap
    base_tick = _sample_tick("hm_m1", turn=5)
    heatmap = BeliefHeatmap(
        agent_id="agent_0",
        ghost_probabilities={Position(1, 3): 0.75, Position(2, 3): 0.25},
        rival_probabilities={Position(3, 3): 0.9},
        entropy=0.81,
        turn=5,
    )
    agent_with_hm = AgentTelemetrySnapshot(
        agent_id=base_tick.agents[0].agent_id,
        profile=base_tick.agents[0].profile,
        position=base_tick.agents[0].position,
        alive=base_tick.agents[0].alive,
        wallet=base_tick.agents[0].wallet,
        lives=base_tick.agents[0].lives,
        turns_survived=base_tick.agents[0].turns_survived,
        score=base_tick.agents[0].score,
        grace_shield_turns=0,
        power_pellet_turns=5,
        sonar_turns=0,
        emp_turns=0,
        move=base_tick.agents[0].move,
        planned_path=base_tick.agents[0].planned_path,
        decision_class=base_tick.agents[0].decision_class,
        id3_trace=base_tick.agents[0].id3_trace,
        explored_count=base_tick.agents[0].explored_count,
        visible_tiles=base_tick.agents[0].visible_tiles,
        belief_heatmap=heatmap,
    )
    tick_hm = TelemetryTick(
        match_id="hm_m1",
        turn=5,
        total_money_supply=base_tick.total_money_supply,
        remaining_coins=base_tick.remaining_coins,
        agents=(agent_with_hm, base_tick.agents[1]),
        ghosts=base_tick.ghosts,
        auction_order_book=base_tick.auction_order_book,
    )

    server.on_match_start("hm_m1", _sample_layout(), GameConfig())
    server.on_tick(tick_hm)

    res_state = client.get("/api/state")
    assert res_state.status_code == 200
    state_json = res_state.get_json()
    assert "PREDATOR" in state_json["trees"]
    hm_json = state_json["tick"]["agents"][0]["belief_heatmap"]
    assert hm_json is not None
    assert hm_json["ghost_probabilities"]["1,3"] == pytest.approx(0.75)
    assert hm_json["rival_probabilities"]["3,3"] == pytest.approx(0.9)

    # Verify v2.0 UI elements exist in HTML
    html_text = client.get("/").get_data(as_text=True)
    assert "Human Controls" in html_text
    assert "toggle-heatmap" in html_text
    assert "id3-tree-svg" in html_text
    assert "tree-viewport" in html_text
    assert "tree-toolbar" in html_text
    assert "btn-tree-reset" in html_text
    assert "btn-tree-zoom-in" in html_text
    assert "btn-tree-zoom-out" in html_text
    assert "toggle-tree-focus" in html_text
    assert "tree-zoom-label" in html_text
    assert "tree-active-glow" in html_text
    assert "replay-slider" in html_text
    assert "/api/human/move" in html_text
    assert "/api/human/bid" in html_text
    assert "/api/replay/load" in html_text


def test_dashboard_replay_loader_and_endpoints() -> None:
    server = DashboardServer()
    app = server.create_app()
    client = app.test_client()

    # Before loading any replay
    res_meta_empty = client.get("/api/replay/meta")
    assert res_meta_empty.status_code == 200
    assert res_meta_empty.get_json() == {"loaded": False, "meta": None}
    assert client.get("/api/replay/frame/0").status_code == 404

    # Empty or malformed JSONL raises ValueError and returns 400 via API
    with pytest.raises(ValueError):
        server.load_replay_jsonl("")
    with pytest.raises(ValueError):
        server.load_replay_jsonl("   \n{bad json\n{\"unknown\": 1}")

    assert client.post("/api/replay/load", json={"jsonl": ""}).status_code == 400
    assert client.post("/api/replay/load", json={"jsonl": "{malformed"}).status_code == 400
    assert client.post("/api/replay/load", json={}).status_code == 400
    assert client.post("/api/replay/load", data="raw", content_type="text/plain").status_code == 400

    # Build ReplayMetadata + ReplayFrame JSONL with a blank line and trailing malformed line
    layout = _sample_layout()
    summary = _sample_summary("rep_m1")
    meta_hdr = ReplayMetadata(
        match_id="rep_m1",
        layout=layout,
        config=GameConfig(),
        summary=summary,
        total_frames=2,
    )
    frame0 = ReplayFrame(
        match_id="rep_m1",
        turn=1,
        tick=_sample_tick("rep_m1", turn=1),
        frame_index=0,
        remaining_coin_positions=frozenset({Position(1, 2)}),
        ghost_pressure_tier=1,
        liquidity_tax_collected=2.5,
        layout=layout,
    )
    frame1 = ReplayFrame(
        match_id="rep_m1",
        turn=2,
        tick=_sample_tick("rep_m1", turn=2),
        frame_index=1,
        remaining_coin_positions=frozenset(),
        is_terminal=True,
        layout=layout,
    )
    jsonl_text = "\n".join(
        [
            dumps_contract(meta_hdr),
            "",
            dumps_contract(frame0),
            "{corrupt_line_ignored",
            dumps_contract(frame1),
        ]
    )

    res_load = client.post("/api/replay/load", json={"jsonl": jsonl_text})
    assert res_load.status_code == 200
    load_data = res_load.get_json()
    assert load_data["loaded"] is True
    assert load_data["meta"]["match_id"] == "rep_m1"
    assert load_data["meta"]["total_frames"] == 2
    assert load_data["meta"]["layout"]["layout_name"] == "test_arena"
    assert load_data["meta"]["summary"]["winner_id"] == "agent_0"

    res_meta = client.get("/api/replay/meta")
    assert res_meta.status_code == 200
    meta_json = res_meta.get_json()
    assert meta_json["loaded"] is True
    assert meta_json["meta"]["total_frames"] == 2

    res_f0 = client.get("/api/replay/frame/0")
    assert res_f0.status_code == 200
    f0_json = res_f0.get_json()
    assert f0_json["turn"] == 1
    assert f0_json["ghost_pressure_tier"] == 1
    assert f0_json["liquidity_tax_collected"] == pytest.approx(2.5)
    assert f0_json["tick"]["agents"][0]["agent_id"] == "agent_0"

    res_f1 = client.get("/api/replay/frame/1")
    assert res_f1.status_code == 200
    assert res_f1.get_json()["is_terminal"] is True

    # Out of range returns 404
    assert client.get("/api/replay/frame/2").status_code == 404
    assert client.get("/api/replay/frame/999").status_code == 404

    # Also test loading bare TelemetryTick lines (Sequence[str]) directly
    direct_meta = server.load_replay_jsonl(
        [dumps_contract(_sample_tick("tick_only", turn=3)), dumps_contract(summary)]
    )
    assert isinstance(direct_meta, ReplayMetadata)
    assert direct_meta.match_id == "tick_only"
    assert direct_meta.total_frames == 1
    assert direct_meta.summary is not None
    assert client.get("/api/replay/frame/0").get_json()["tick"]["turn"] == 3


def test_dashboard_security_and_edge_hardening(tmp_path: Path) -> None:
    server = DashboardServer(max_replay_bytes=4096, max_pending_agents=4)
    app = server.create_app()
    client = app.test_client()

    # 1. HTML dashboard uses DOM nodes (textContent / replaceChildren), zero unsafe HTML/eval sinks
    html = client.get("/").get_data(as_text=True)
    assert ".innerHTML" not in html
    assert ".outerHTML" not in html
    assert "insertAdjacentHTML" not in html
    assert "document.write" not in html
    assert "eval(" not in html
    assert "/api/replay/meta" in html

    # Verify extracted <script> parses cleanly with Node.js syntax check when available
    script_match = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
    assert script_match is not None
    node_bin = shutil.which("node")
    if node_bin is not None:
        js_path = tmp_path / "dashboard.js"
        js_path.write_text(script_match.group(1), encoding="utf-8")
        res_node = subprocess.run(
            [node_bin, "--check", str(js_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_node.returncode == 0, f"JS syntax check failed: {res_node.stderr}"

    # 2. agent_id format validation & max_pending_agents / allowlist enforcement
    assert client.post("/api/human/move", json={"direction": "NORTH", "agent_id": "<script>"}).status_code == 400
    assert client.post("/api/human/move", json={"direction": "NORTH", "agent_id": "a" * 65}).status_code == 400
    for idx in range(4):
        assert client.post("/api/human/move", json={"direction": "NORTH", "agent_id": f"p_{idx}"}).status_code == 200
    assert client.post("/api/human/move", json={"direction": "NORTH", "agent_id": "p_overflow"}).status_code == 400
    for idx in range(4):
        assert server.poll_command(f"p_{idx}") is not None

    server.set_allowed_human_agents(("pacman_0",))
    assert client.post("/api/human/move", json={"direction": "EAST", "agent_id": "pacman_1"}).status_code == 400
    assert client.post("/api/human/move", json={"direction": "EAST", "agent_id": "pacman_0"}).status_code == 200

    # 3. Control & human endpoint small payload cap + 1e309 finite float rejection
    oversized_msg = "x" * 20000
    assert client.post("/api/control", json={"action": "focus", "value": oversized_msg}).status_code == 400
    assert (
        client.post(
            "/api/human/bid",
            data='{"amount": 1e309}',
            content_type="application/json",
        ).status_code
        == 400
    )

    # 4. Replay rejects 1e309 float overflow, handles escaped JSON under max_replay_bytes, and rejects ragged layout
    tick_ok = dumps_contract(_sample_tick("rep_ok", turn=1))
    assert len(tick_ok.encode("utf-8")) < 4096
    bad_inf_line = '{"turn": 1, "agents": [{"score": 1e309}], "ghosts": []}'
    assert client.post("/api/replay/load", json={"jsonl": bad_inf_line}).status_code == 400

    # Escaped JSON body > 4096 even while raw JSONL < 4096 succeeds cleanly
    pad_jsonl = "\n".join([tick_ok, '{"pad": "' + ("a" * (3900 - len(tick_ok))) + '"}'])
    assert len(pad_jsonl.encode("utf-8")) <= 4096
    assert client.post("/api/replay/load", json={"jsonl": pad_jsonl}).status_code == 200

    # Over-limit raw JSONL (> max_replay_bytes) fails cleanly
    too_big_jsonl = tick_ok + "\n" + ('{"x": "' + ("a" * 4100) + '"}')
    assert client.post("/api/replay/load", json={"jsonl": too_big_jsonl}).status_code == 400

    # Ragged layout walls in header falls back safely to None instead of raising or storing invalid layout
    ragged_hdr = '{"match_id": "bad_layout", "layout": {"width": 3, "height": 2, "walls": [[true, true]]}, "total_frames": 1}'
    meta_ragged = server.load_replay_jsonl(f"{ragged_hdr}\n{tick_ok}")
    assert meta_ragged.layout is None

    # String-encoded "NaN" / "Infinity" in replay summary must NEVER poison meta or trigger 500
    nan_summary = (
        '{"match_id": "bad_sum", "winner_id": "p0", "standings": ['
        '{"rank": 1, "agent_id": "p0", "profile": "PREDATOR", '
        '"final_wallet": "NaN", "turns_survived": 5, "remaining_lives": 3, "final_score": 100.0}]}'
    )
    res_nan_sum = client.post("/api/replay/load", json={"jsonl": f"{tick_ok}\n{nan_summary}"})
    assert res_nan_sum.status_code == 200
    assert res_nan_sum.get_json()["meta"]["summary"] is None
    assert client.get("/api/replay/meta").status_code == 200


def test_dashboard_v21_landmarks_and_dom_safety(tmp_path: Path) -> None:
    server = DashboardServer()
    client = server.create_app().test_client()
    html = client.get("/").get_data(as_text=True)

    # New v2.1 landmarks
    for landmark in (
        "agents-list",
        "human-dock",
        "replay-dock",
        "replay-markers",
        "event-ticker",
        "id3-breadcrumb",
        "btn-space-action",
        "auction-progress-fill",
        "mode-badge",
        "requestAnimationFrame",
    ):
        assert landmark in html, f"Missing v2.1 landmark: {landmark}"

    # Preserved legacy landmarks
    for legacy in (
        "Human Controls",
        "Auction Order Book",
        "ID3 Decision Tree Trace",
        "Fog Focus",
        "tree-viewport",
        "tree-active-glow",
        "arena-canvas",
        "/api/human/move",
        "/api/human/bid",
        "/api/replay/load",
        "/api/replay/meta",
    ):
        assert legacy in html, f"Missing preserved landmark: {legacy}"

    # Zero unsafe DOM sinks
    for forbidden in (".innerHTML", ".outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert forbidden not in html, f"Forbidden DOM/JS sink found: {forbidden}"

    # Single attribute-free <script>...</script> passing node --check
    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert len(scripts) == 1
    assert "<script " not in html
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required to syntax-check dashboard script"
    js_path = tmp_path / "dashboard_v21.js"
    js_path.write_text(scripts[0], encoding="utf-8")
    res_node = subprocess.run(
        [node_bin, "--check", str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_node.returncode == 0, f"node --check failed: {res_node.stderr}"


def test_dashboard_state_payload_and_replay_markers() -> None:
    server = DashboardServer()
    client = server.create_app().test_client()

    init_state = client.get("/api/state").get_json()
    assert init_state["human_mode"] is False
    assert init_state["human_agents"] == []
    assert init_state["replay_loaded"] is False

    server.set_allowed_human_agents(["pacman_2", "pacman_0"])
    human_state = client.get("/api/state").get_json()
    assert human_state["human_mode"] is True
    assert human_state["human_agents"] == ["pacman_0", "pacman_2"]

    base = _sample_tick("markers_m1", turn=1)
    # Frame 0: no auction, 3 lives each, no events
    tick0 = TelemetryTick(
        match_id="markers_m1",
        turn=1,
        total_money_supply=base.total_money_supply,
        remaining_coins=base.remaining_coins,
        agents=base.agents,
        ghosts=base.ghosts,
        auction_order_book=None,
        events=(),
    )
    # Frame 1: auction event + order book
    tick1 = TelemetryTick(
        match_id="markers_m1",
        turn=2,
        total_money_supply=base.total_money_supply,
        remaining_coins=base.remaining_coins,
        agents=base.agents,
        ghosts=base.ghosts,
        auction_order_book=base.auction_order_book,
        events=(
            GameEvent(
                event_type=EventType.AUCTION_OPENED,
                turn=2,
                message="Vickrey auction opened for POWER_PELLET",
            ),
        ),
    )
    # Frame 2: life loss via lives decrement (without explicit death event)
    reduced_agent0 = AgentTelemetrySnapshot(
        agent_id=base.agents[0].agent_id,
        profile=base.agents[0].profile,
        position=base.agents[0].position,
        alive=True,
        wallet=base.agents[0].wallet,
        lives=base.agents[0].lives - 1,
        turns_survived=base.agents[0].turns_survived + 1,
        score=base.agents[0].score,
        grace_shield_turns=3,
        power_pellet_turns=0,
        sonar_turns=0,
        emp_turns=0,
        move=base.agents[0].move,
    )
    tick2 = TelemetryTick(
        match_id="markers_m1",
        turn=3,
        total_money_supply=base.total_money_supply,
        remaining_coins=base.remaining_coins,
        agents=(reduced_agent0, base.agents[1]),
        ghosts=base.ghosts,
        auction_order_book=None,
        events=(),
    )
    # Frame 3: explicit AGENT_DIED event
    tick3 = TelemetryTick(
        match_id="markers_m1",
        turn=4,
        total_money_supply=base.total_money_supply,
        remaining_coins=base.remaining_coins,
        agents=(reduced_agent0, base.agents[1]),
        ghosts=base.ghosts,
        auction_order_book=None,
        events=(
            GameEvent(
                event_type=EventType.AGENT_DIED,
                turn=4,
                agent_id="agent_1",
                message="agent_1 caught by ghost",
            ),
        ),
    )

    jsonl_lines = "\n".join(dumps_contract(t) for t in (tick0, tick1, tick2, tick3))
    res_load = client.post("/api/replay/load", json={"jsonl": jsonl_lines})
    assert res_load.status_code == 200

    state_after = client.get("/api/state").get_json()
    assert state_after["replay_loaded"] is True

    meta_resp = client.get("/api/replay/meta").get_json()
    assert meta_resp["loaded"] is True
    markers = meta_resp["markers"]
    assert markers == [
        {
            "frame_index": 1,
            "turn": 2,
            "kind": "auction",
            "label": "Vickrey auction opened for POWER_PELLET",
        },
        {
            "frame_index": 2,
            "turn": 3,
            "kind": "life_loss",
            "label": "T3 agent_0 life 3->2",
        },
        {
            "frame_index": 3,
            "turn": 4,
            "kind": "life_loss",
            "label": "agent_1 caught by ghost",
        },
    ]


def test_dashboard_on_tick_latency_under_1ms() -> None:
    server = DashboardServer()
    server.set_tree_topologies({"agent_0": _sample_tree_payload(BehaviorProfile.PREDATOR)})
    server.on_match_start("perf_m1", _sample_layout(), GameConfig())
    tick = _sample_tick("perf_m1", turn=5)

    for _ in range(10):
        server.on_tick(tick)

    n_ticks = 200
    t0 = time.perf_counter()
    for _ in range(n_ticks):
        server.on_tick(tick)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_ms = elapsed_ms / n_ticks
    assert mean_ms < 1.0, f"on_tick() mean latency {mean_ms:.4f} ms exceeded 1.0 ms"


def _build_58_node_tree_payload(agent_id: str, profile: BehaviorProfile) -> TreeVisualPayload:
    # 1 root + 3 internal + 54 leaves = 58 nodes, 57 edges
    nodes: list[TreeVisualNode] = [
        TreeVisualNode(
            node_id=0,
            is_leaf=False,
            depth=0,
            samples=200,
            entropy=0.95,
            info_gain=0.41,
            split_attribute="ghost_distance",
            majority_class=DecisionClass.EXPLORE_ASTAR,
            label="ghost_distance",
            active=True,
        ),
        TreeVisualNode(
            node_id=1,
            is_leaf=False,
            depth=1,
            samples=80,
            entropy=0.72,
            info_gain=0.25,
            split_attribute="wealth_tier",
            majority_class=DecisionClass.AGGRESSIVE_BID,
            label="wealth_tier",
            parent_id=0,
            edge_label="NEAR",
            active=True,
        ),
        TreeVisualNode(
            node_id=2,
            is_leaf=False,
            depth=1,
            samples=70,
            entropy=0.61,
            info_gain=0.19,
            split_attribute="life_status",
            majority_class=DecisionClass.FLEE_MINIMAX,
            label="life_status",
            parent_id=0,
            edge_label="CRITICAL",
            active=False,
        ),
        TreeVisualNode(
            node_id=3,
            is_leaf=False,
            depth=1,
            samples=50,
            entropy=0.51,
            info_gain=0.15,
            split_attribute="fog_uncertainty",
            majority_class=DecisionClass.HUNT_POWER,
            label="fog_uncertainty",
            parent_id=0,
            edge_label="SAFE",
            active=False,
        ),
    ]
    edges: list[TreeVisualEdge] = [
        TreeVisualEdge(source_id=0, target_id=1, branch_label="NEAR", samples=80, active=True),
        TreeVisualEdge(source_id=0, target_id=2, branch_label="CRITICAL", samples=70, active=False),
        TreeVisualEdge(source_id=0, target_id=3, branch_label="SAFE", samples=50, active=False),
    ]
    branch_labels = ("RICH", "MEDIUM", "POOR")
    for idx in range(54):
        nid = 4 + idx
        parent = 1 + (idx % 3)
        blabel = branch_labels[idx // 18] if idx < 3 else f"b_{idx}"
        if parent == 1 and idx == 0:
            blabel = "RICH"
        nodes.append(
            TreeVisualNode(
                node_id=nid,
                is_leaf=True,
                depth=2,
                samples=5,
                entropy=0.2,
                split_attribute=None,
                majority_class=DecisionClass.AGGRESSIVE_BID,
                prediction=DecisionClass.AGGRESSIVE_BID,
                label="AGGRESSIVE_BID",
                parent_id=parent,
                edge_label=blabel,
                active=(nid == 4),
            )
        )
        edges.append(
            TreeVisualEdge(
                source_id=parent,
                target_id=nid,
                branch_label=blabel,
                samples=5,
                active=(nid == 4),
            )
        )
    assert len(nodes) == 58
    assert len(edges) == 57
    return TreeVisualPayload(
        tree_id=f"tree_{agent_id}",
        generation=1,
        profile=profile,
        nodes=tuple(nodes),
        edges=tuple(edges),
        active_node_ids=(0, 1, 4),
        active_edge_keys=("0->1", "1->4"),
        root_id=0,
        predicted_class=DecisionClass.AGGRESSIVE_BID,
        confidence=0.92,
        agent_id=agent_id,
        turn=1,
    )


def test_serialize_tick_fast_parity_with_to_json_dict() -> None:
    base = _sample_tick("parity_m1", turn=12)
    heatmap = BeliefHeatmap(
        agent_id="agent_0",
        ghost_probabilities={Position(1, 3): 0.7, Position(2, 3): 0.3},
        rival_probabilities={Position(3, 1): 0.85},
        entropy=0.64,
        turn=12,
    )
    agent0 = AgentTelemetrySnapshot(
        agent_id=base.agents[0].agent_id,
        profile=base.agents[0].profile,
        position=base.agents[0].position,
        alive=base.agents[0].alive,
        wallet=base.agents[0].wallet,
        lives=base.agents[0].lives,
        turns_survived=base.agents[0].turns_survived,
        score=base.agents[0].score,
        grace_shield_turns=base.agents[0].grace_shield_turns,
        power_pellet_turns=base.agents[0].power_pellet_turns,
        sonar_turns=base.agents[0].sonar_turns,
        emp_turns=base.agents[0].emp_turns,
        move=base.agents[0].move,
        planned_path=base.agents[0].planned_path,
        decision_class=base.agents[0].decision_class,
        id3_trace=base.agents[0].id3_trace,
        explored_count=base.agents[0].explored_count,
        visible_tiles=base.agents[0].visible_tiles,
        belief_heatmap=heatmap,
    )
    events = (
        GameEvent(
            event_type=EventType.AUCTION_CLEARED,
            turn=12,
            agent_id="agent_0",
            message="Cleared POWER_PELLET",
            metadata={"item_type": ItemType.POWER_PELLET, "price": 18.0},
        ),
        GameEvent(
            event_type=EventType.TICK_COMPLETED,
            turn=12,
            message="Tick 12 done",
        ),
    )
    tick = TelemetryTick(
        match_id="parity_m1",
        turn=12,
        total_money_supply=base.total_money_supply,
        remaining_coins=base.remaining_coins,
        agents=(agent0, base.agents[1]),
        ghosts=base.ghosts,
        auction_order_book=base.auction_order_book,
        events=events,
    )

    fast = _serialize_tick_fast(tick)
    ref = to_json_dict(tick)

    assert fast.keys() == ref.keys()
    for a_fast, a_ref in zip(fast["agents"], ref["agents"], strict=True):
        assert sorted((p["row"], p["col"]) for p in a_fast["visible_tiles"]) == sorted(
            (p["row"], p["col"]) for p in a_ref["visible_tiles"]
        )
        a_fast_norm = {**a_fast, "visible_tiles": a_ref["visible_tiles"]}
        assert a_fast_norm == a_ref

    fast_norm = {**fast, "agents": ref["agents"]}
    assert fast_norm == ref


def test_dashboard_overflow_recursion_and_unlengthed_security() -> None:
    server = DashboardServer(max_replay_bytes=16384)
    app = server.create_app()
    client = app.test_client()

    # 1. OverflowError (10**400) safety on /api/control, /api/human/bid, and /api/replay/load
    huge_int_str = str(10**400)
    res_ctrl_overflow = client.post(
        "/api/control",
        data=f'{{"action": "speed", "value": {huge_int_str}}}',
        content_type="application/json",
    )
    assert res_ctrl_overflow.status_code == 400

    res_bid_overflow = client.post(
        "/api/human/bid",
        data=f'{{"amount": {huge_int_str}}}',
        content_type="application/json",
    )
    assert res_bid_overflow.status_code == 400

    tick_ok = dumps_contract(_sample_tick("sec_m1", turn=1))
    hdr_overflow_cfg = (
        f'{{"match_id": "sec_m1", "total_frames": 1, '
        f'"config": {{"initial_wallet": {huge_int_str}}}}}'
    )
    res_rep_overflow = client.post(
        "/api/replay/load",
        json={"jsonl": f"{hdr_overflow_cfg}\n{tick_ok}"},
    )
    assert res_rep_overflow.status_code == 200
    assert res_rep_overflow.get_json()["meta"]["config"] is None

    # 2. RecursionError & bad scalar type safety in /api/replay/load and /api/control
    deep_nested = "[" * 1500 + "1" + "]" * 1500
    res_deep_ctrl = client.post(
        "/api/control",
        data=f'{{"action": "focus", "value": {deep_nested}}}',
        content_type="application/json",
    )
    assert res_deep_ctrl.status_code == 400

    bad_cfg_hdr = (
        '{"match_id": "sec_m2", "total_frames": 1, '
        '"config": {"num_agents": "four", "initial_wallet": ["nested"], "max_turns": true}}'
    )
    res_bad_cfg = client.post(
        "/api/replay/load",
        json={"jsonl": f"{bad_cfg_hdr}\n{tick_ok}"},
    )
    assert res_bad_cfg.status_code == 200
    assert res_bad_cfg.get_json()["meta"]["config"] is None

    res_deep_rep = client.post(
        "/api/replay/load",
        json={"jsonl": f"{deep_nested}\n{tick_ok}"},
    )
    assert res_deep_rep.status_code == 200

    # 3. Un-lengthed (CONTENT_LENGTH absent) 20 KiB payload to POST /api/control -> 400
    oversized_body = json.dumps({"action": "focus", "value": "x" * (20 * 1024)}).encode("utf-8")
    assert len(oversized_body) > 20 * 1024
    res_chunked = client.post(
        "/api/control",
        input_stream=io.BytesIO(oversized_body),
        content_type="application/json",
        environ_base={"CONTENT_LENGTH": ""},
    )
    assert res_chunked.status_code == 400


def test_dashboard_4_agent_real_scale_on_tick_benchmark() -> None:
    server = DashboardServer()
    profiles = (
        BehaviorProfile.PREDATOR,
        BehaviorProfile.SPECULATOR,
        BehaviorProfile.SURVIVOR,
        BehaviorProfile.BALANCED,
    )
    topologies = {
        f"pacman_{i}": _build_58_node_tree_payload(f"pacman_{i}", profiles[i])
        for i in range(4)
    }
    server.set_tree_topologies(topologies)
    server.on_match_start("bench_4p", _sample_layout(), GameConfig())

    visible_90 = frozenset(Position(r, c) for r in range(9) for c in range(10))
    ghost_probs = {Position(r, c): 0.01 for r in range(5) for c in range(9)}
    rival_probs = {Position(r + 5, c): 0.01 for r in range(5) for c in range(9)}
    agents = tuple(
        AgentTelemetrySnapshot(
            agent_id=f"pacman_{i}",
            profile=profiles[i],
            position=Position(1, 1 + i),
            alive=True,
            wallet=40.0 + i,
            lives=3,
            turns_survived=10,
            score=70.0 + i,
            grace_shield_turns=0,
            power_pellet_turns=0,
            sonar_turns=0,
            emp_turns=0,
            move=Direction.EAST,
            planned_path=(Position(1, 1 + i), Position(1, 2 + i)),
            decision_class=DecisionClass.AGGRESSIVE_BID,
            id3_trace=_sample_trace(profiles[i]),
            explored_count=90,
            visible_tiles=visible_90,
            belief_heatmap=BeliefHeatmap(
                agent_id=f"pacman_{i}",
                ghost_probabilities=ghost_probs,
                rival_probabilities=rival_probs,
                entropy=0.85,
                turn=10,
            ),
        )
        for i in range(4)
    )
    base = _sample_tick("bench_4p", turn=10)
    tick = TelemetryTick(
        match_id="bench_4p",
        turn=10,
        total_money_supply=166.0,
        remaining_coins=12,
        agents=agents,
        ghosts=base.ghosts,
        auction_order_book=base.auction_order_book,
        events=(),
    )

    for _ in range(15):
        server.on_tick(tick)

    gc.collect()
    gc_before = sum(s["collected"] for s in gc.get_stats())
    n_ticks = 350
    t0 = time.perf_counter()
    for _ in range(n_ticks):
        server.on_tick(tick)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gc_after = sum(s["collected"] for s in gc.get_stats())

    mean_ms = elapsed_ms / n_ticks
    assert mean_ms < 1.0, f"4-agent on_tick() mean latency {mean_ms:.4f} ms exceeded 1.0 ms"
    assert (gc_after - gc_before) == 0, f"Expected zero GC collections during on_tick loop, got {gc_after - gc_before}"

    # Verify /api/trees materializes node/edge active flags accurately
    trees = server.get_tree_topologies()
    assert len(trees) == 4
    assert trees["pacman_0"]["active_node_ids"] == [0, 2, 5]
    assert any(n["node_id"] == 5 and n["active"] is True for n in trees["pacman_0"]["nodes"])
    assert any(n["node_id"] == 1 and n["active"] is False for n in trees["pacman_0"]["nodes"])


def test_dashboard_pass1_ux_landmarks_and_js_guards(tmp_path: Path) -> None:
    server = DashboardServer()
    html = server.create_app().test_client().get("/").get_data(as_text=True)

    for expected in (
        "ResizeObserver",
        "resizeAndDrawCanvas",
        "replayMarkersSig",
        "--agent-sig",
        "grid-template-rows: auto minmax(0, 1fr)",
        "isContentEditable",
        "e.ctrlKey || e.metaKey || e.altKey",
    ):
        assert expected in html, f"Missing expected Pass-1 fix landmark: {expected}"

    # Zero inline event handler attributes in HTML markup
    html_without_script = re.sub(r"<script>.*?</script>", "", html, flags=re.DOTALL)
    assert re.search(r"\bon[a-z]+\s*=", html_without_script, flags=re.IGNORECASE) is None

    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert len(scripts) == 1
    assert "<script " not in html
    node_bin = shutil.which("node")
    if node_bin is not None:
        js_path = tmp_path / "dashboard_pass1.js"
        js_path.write_text(scripts[0], encoding="utf-8")
        res_node = subprocess.run(
            [node_bin, "--check", str(js_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_node.returncode == 0, f"node --check failed: {res_node.stderr}"


def test_dashboard_v22_editorial_theme_and_anti_cliche(tmp_path: Path) -> None:
    server = DashboardServer()
    html = server.create_app().test_client().get("/").get_data(as_text=True)

    assert "Pacman Market Survival // Cyber-Arena v2.2" in html

    # Warm Technical Paper default tokens
    for token in (
        "#F3EFE6",
        "#FAF8F3",
        "#E6E0D4",
        "#1C1917",
        "#E03C1F",
        "#1D4ED8",
        "#15803D",
        "#B45309",
        "#7F1D1D",
        "rgba(28, 25, 23, 0.22)",
    ):
        assert token in html, f"Missing Warm Technical Paper token: {token}"

    # Anodized Graphite theme toggle landmarks
    for landmark in (
        "data-theme",
        "graphite",
        "btn-theme-toggle",
        "toggleTheme",
        "theme-label",
    ):
        assert landmark in html, f"Missing dual-theme landmark: {landmark}"

    # WCAG AA contrast & sight-cone visibility tokens
    for aa_token in (
        "--p0-text: #B42810;",
        "--p3: #9A3412;",
        "--status-ok: #116932;",
        "--status-warn: #9A3412;",
        "--agent-sig-text",
        "getAgentTextColor",
        "agentTextColors",
        "treeHeaderActiveFg",
        'treeHeaderActive: "#C22E14"',
        'treeHeaderActiveFg: "#111317"',
        "sightTickColor",
        ".effect-bribe { color: var(--p3); border-color: var(--p3); }",
        'style="color: var(--p3);">&#9679; Coin / Bribe',
    ):
        assert aa_token in html, f"Missing WCAG AA contrast token: {aa_token}"

    # Zero banned legacy dark-neon clichés & SVG blur filters
    html_lower = html.lower()
    for banned in (
        "#05080f",
        "#070b12",
        "#0d1422",
        "#141e30",
        "#00f5d4",
        "#ff2e63",
        "#39ff14",
        "rgba(5, 8, 15",
        "#0e182a",
        "<filter",
        "fegaussianblur",
    ):
        assert banned not in html_lower, f"Banned legacy cliché or blur filter found: {banned}"

    # DOM/XSS safety & single attribute-free script passing node --check
    for forbidden in (".innerHTML", ".outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert forbidden not in html, f"Forbidden DOM/JS sink found: {forbidden}"
    html_without_script = re.sub(r"<script>.*?</script>", "", html, flags=re.DOTALL)
    assert re.search(r"\bon[a-z]+\s*=", html_without_script, flags=re.IGNORECASE) is None

    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert len(scripts) == 1
    assert "<script " not in html
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required to syntax-check dashboard script"
    js_path = tmp_path / "dashboard_v22.js"
    js_path.write_text(scripts[0], encoding="utf-8")
    res_node = subprocess.run(
        [node_bin, "--check", str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_node.returncode == 0, f"node --check failed: {res_node.stderr}"


def test_ast_import_isolation() -> None:
    telemetry_dir = Path(__file__).resolve().parent
    allowed_roots = set(sys.stdlib_module_names) | {
        "core",
        "telemetry",
        "numpy",
        "matplotlib",
        "flask",
        "seaborn",
    }
    forbidden_lanes = {"engine", "market", "brain", "agents", "arena", "main", "pygame", "werkzeug"}

    py_files = sorted(p for p in telemetry_dir.glob("*.py") if p.name != "test_telemetry.py")
    assert len(py_files) >= 5

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_lanes, f"Forbidden import {alias.name} in {py_file.name}"
                    assert root in allowed_roots, f"Unapproved import {alias.name} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    # Relative import inside telemetry/
                    continue
                if node.module is None:
                    continue
                root = node.module.split(".")[0]
                if root == "core":
                    assert node.module == "core.contracts" or node.module.startswith("core.contracts."), (
                        f"Only core.contracts may be imported from core in {py_file.name}, got {node.module}"
                    )
                assert root not in forbidden_lanes, f"Forbidden import {node.module} in {py_file.name}"
                assert root in allowed_roots, f"Unapproved import {node.module} in {py_file.name}"
