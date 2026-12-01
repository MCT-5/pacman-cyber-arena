"""Unit and isolation tests for Lane 4 (`telemetry/`)."""

from __future__ import annotations

import ast
import json
import sys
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
    Bid,
    DecisionClass,
    DecisionLogRecord,
    DecisionStepTrace,
    Direction,
    FeatureVector,
    FogUncertaintyBucket,
    GameConfig,
    GhostDistanceBucket,
    GhostMode,
    GhostTelemetrySnapshot,
    ID3DecisionTrace,
    ItemCategory,
    ItemType,
    LifeStatusBucket,
    MatchSummary,
    Position,
    StaticMazeLayout,
    TelemetrySinkProtocol,
    TelemetryTick,
    WealthTierBucket,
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
    assert isinstance(DashboardServer(), TelemetrySinkProtocol)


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
