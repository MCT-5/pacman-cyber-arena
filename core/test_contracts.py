"""Unit tests for core.contracts immutability, anti-cheat boundaries, and serialization."""

from __future__ import annotations

import ast
import json
import math
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from types import MappingProxyType

import pytest

from core.contracts import (
    ITEM_CATALOG,
    ITEM_CATEGORY_MAP,
    ActiveEffect,
    AgentAction,
    AgentMatchStanding,
    AgentObservation,
    AgentProtocol,
    AgentTelemetrySnapshot,
    AuctionLot,
    AuctionOrderBook,
    AuctionResult,
    AuctionStatus,
    AuctionTrigger,
    AuctionType,
    BehaviorProfile,
    BeliefHeatmap,
    Bid,
    ContractJSONEncoder,
    DecisionClass,
    DecisionLogRecord,
    DecisionStepTrace,
    Direction,
    EffectType,
    EventType,
    FeatureName,
    FeatureVector,
    FogUncertaintyBucket,
    GameConfig,
    GameEvent,
    GhostDistanceBucket,
    GhostMode,
    GhostTelemetrySnapshot,
    HumanCommand,
    ID3DecisionTrace,
    ItemCategory,
    ItemType,
    LifeStatusBucket,
    MatchSummary,
    Position,
    PublicAuctionState,
    PublicAuctionSummary,
    ReplayFrame,
    ReplayMetadata,
    SearchAlgorithm,
    SelfAgentState,
    StaticMazeLayout,
    TelemetryTick,
    TreeVisualEdge,
    TreeVisualNode,
    TreeVisualPayload,
    VisibleAgentInfo,
    VisibleGhostInfo,
    WealthTierBucket,
    compute_score,
    discretize_features,
    dumps_contract,
    to_json_dict,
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
        spawn_points=(Position(1, 1), Position(1, 3), Position(3, 1), Position(3, 3)),
        ghost_spawns=(Position(2, 1),),
        initial_coins=frozenset({Position(1, 2), Position(3, 2)}),
    )


def _sample_observation(*, sonar_active: bool = False) -> AgentObservation:
    layout = _sample_layout()
    self_state = SelfAgentState(
        agent_id="pacman_0",
        position=Position(1, 1),
        wallet=60.0,
        lives=3,
        grace_shield_turns=0,
        power_pellet_turns=0,
        sonar_turns=10 if sonar_active else 0,
        emp_turns=0,
        turns_survived=12,
        alive=True,
        active_effects=(
            ActiveEffect(
                effect_type=EffectType.GRACE_SHIELD,
                remaining_turns=1,
                source_agent_id="pacman_0",
            ),
        ),
    )
    public_auction = PublicAuctionState(
        auction_id="auc_30",
        auction_type=AuctionType.VICKREY,
        item_type=ItemType.POWER_PELLET,
        item_category=ItemCategory.OFFENSIVE,
        reserve_price=30.0,
        current_price=30.0,
        ticks_remaining=1,
        inflation_multiplier=1.2,
        status=AuctionStatus.OPEN,
    )
    return AgentObservation(
        turn=30,
        self_state=self_state,
        static_layout=layout,
        visible_coins=frozenset({Position(1, 2)}),
        visible_agents=(
            VisibleAgentInfo(
                agent_id="pacman_1",
                position=Position(1, 3),
                alive=True,
                has_power_pellet=False,
                has_shield=True,
                is_emp_affected=False,
            ),
        ),
        visible_ghosts=(
            VisibleGhostInfo(
                ghost_id="ghost_0",
                position=Position(2, 1),
                frightened=False,
                bribed_target_id=None,
            ),
        ),
        explored_tiles=frozenset({Position(1, 1), Position(1, 2), Position(2, 1)}),
        visibility_radius=4,
        sonar_active=sonar_active,
        public_auction=public_auction,
        market_avg_price=35.0,
        recent_events=(
            GameEvent(
                event_type=EventType.AUCTION_OPENED,
                turn=30,
                message="Auction opened",
                metadata={"item": "POWER_PELLET"},
            ),
        ),
        legal_directions=(Direction.EAST, Direction.SOUTH, Direction.STOP),
    )


def test_stdlib_only_imports() -> None:
    contracts_path = Path(__file__).with_name("contracts.py")
    tree = ast.parse(contracts_path.read_text(encoding="utf-8"))
    allowed_roots = {
        "__future__",
        "collections",
        "dataclasses",
        "enum",
        "json",
        "math",
        "types",
        "typing",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed_roots
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            assert node.module.split(".")[0] in allowed_roots


def test_config_and_enums_completeness() -> None:
    cfg = GameConfig()
    assert cfg.num_agents == 4
    assert cfg.fog_radius == 4
    assert cfg.initial_lives == 3
    assert cfg.low_life_threshold == 1
    assert cfg.respawn_grace_turns == 3
    assert cfg.minimax_trigger_distance == 3
    assert cfg.auction_interval == 30
    assert cfg.power_pellet_duration == 15
    assert cfg.power_pellet_ghost_reward == 25
    assert cfg.sonar_radar_duration == 15
    assert cfg.ghost_bribe_duration == 12
    assert cfg.emp_sabotage_duration == 4
    assert cfg.emp_sabotage_radius == 5
    assert cfg.score_turn_weight == 0.3
    assert cfg.score_life_weight == 10.0

    assert len(ItemType) == 5
    assert len(DecisionClass) == 5
    assert set(AuctionType) == {AuctionType.VICKREY, AuctionType.DUTCH}
    assert set(ITEM_CATEGORY_MAP.keys()) == set(ItemType)
    assert set(ITEM_CATALOG.keys()) == set(ItemType)
    for item_type in ItemType:
        assert ITEM_CATALOG[item_type].category == ITEM_CATEGORY_MAP[item_type]


def test_position_and_direction_helpers() -> None:
    p1 = Position(2, 3)
    p2 = Position(5, 7)
    assert p1.manhattan_distance(p2) == 7
    assert p1.step(Direction.NORTH) == Position(1, 3)
    assert p1.step(Direction.SOUTH) == Position(3, 3)
    assert p1.step(Direction.EAST) == Position(2, 4)
    assert p1.step(Direction.WEST) == Position(2, 2)
    assert p1.step(Direction.STOP) == p1

    assert Direction.NORTH.delta == (-1, 0)
    assert Direction.NORTH.opposite is Direction.SOUTH
    assert Direction.EAST.opposite is Direction.WEST
    assert Direction.STOP.opposite is Direction.STOP


def test_compute_score_formula_and_validation() -> None:
    assert compute_score(100, 50, 3) == 145.0
    assert compute_score(0.0, 0, 0) == 0.0
    assert compute_score(12.5, 10, 2) == 35.5

    with pytest.raises(ValueError):
        compute_score(-1.0, 10, 1)
    with pytest.raises(ValueError):
        compute_score(10.0, -1, 1)
    with pytest.raises(ValueError):
        compute_score(10.0, 10, -1)
    with pytest.raises(ValueError):
        compute_score(math.nan, 10, 1)
    with pytest.raises(ValueError):
        compute_score(math.inf, 10, 1)
    with pytest.raises(TypeError):
        compute_score(True, 10, 1)  # type: ignore[arg-type]


def test_immutability_and_defensive_copying() -> None:
    obs = _sample_observation()
    with pytest.raises(FrozenInstanceError):
        obs.turn = 99  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        obs.self_state.wallet = 9999.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        obs.static_layout.width = 99  # type: ignore[misc]

    # Caller mutating backing dict/list after construction must NOT affect frozen object
    raw_meta = {"secret": 1}
    ev = GameEvent(event_type=EventType.COIN_COLLECTED, turn=1, metadata=raw_meta)
    raw_meta["secret"] = 999
    assert ev.metadata["secret"] == 1
    assert isinstance(ev.metadata, MappingProxyType)
    with pytest.raises(TypeError):
        ev.metadata["secret"] = 2  # type: ignore[index]

    raw_leaf = {"EXPLORE_ASTAR": 5}
    trace = ID3DecisionTrace(
        tree_id="t1",
        generation=0,
        profile=BehaviorProfile.BALANCED,
        features=discretize_features(obs),
        steps=(),
        predicted_class=DecisionClass.EXPLORE_ASTAR,
        confidence=1.0,
        leaf_distribution=raw_leaf,
    )
    raw_leaf["EXPLORE_ASTAR"] = 999
    assert trace.leaf_distribution["EXPLORE_ASTAR"] == 5
    with pytest.raises(TypeError):
        trace.leaf_distribution["X"] = 1  # type: ignore[index]


def test_anti_cheat_observation_and_bid_validation() -> None:
    obs_fields = {f.name for f in fields(AgentObservation)}
    visible_agent_fields = {f.name for f in fields(VisibleAgentInfo)}
    public_auction_fields = {f.name for f in fields(PublicAuctionState)}
    public_summary_fields = {f.name for f in fields(PublicAuctionSummary)}

    # No rival wallets, no sealed bids, no global nearest-entity oracle distances
    assert "wallet" not in visible_agent_fields
    assert "lives" not in visible_agent_fields
    assert "bids" not in public_auction_fields
    assert "bids" not in public_summary_fields
    assert "second_price" not in public_summary_fields
    assert "nearest_ghost_dist" not in obs_fields
    assert "nearest_coin_dist" not in obs_fields

    # AgentProtocol exposes no mutable state fields
    assert "wallet" not in AgentProtocol.__annotations__

    with pytest.raises(ValueError):
        Bid(agent_id="p0", auction_id="a1", amount=-5.0)
    with pytest.raises(ValueError):
        Bid(agent_id="p0", auction_id="a1", amount=math.nan)
    with pytest.raises(TypeError):
        Bid(agent_id="p0", auction_id="a1", amount=True)  # type: ignore[arg-type]


def test_discretize_features_from_observation() -> None:
    obs = _sample_observation(sonar_active=False)
    fv = discretize_features(obs)
    # Ghost at (2,1) vs self at (1,1) -> manhattan distance 1 <= 3 -> CRITICAL
    assert fv.ghost_distance is GhostDistanceBucket.CRITICAL
    assert fv.life_status is LifeStatusBucket.HEALTHY
    # Wallet 60.0 >= 1.5 * 35.0 (52.5) -> RICH
    assert fv.wealth_tier is WealthTierBucket.RICH
    assert fv.auction_item_type is ItemCategory.OFFENSIVE
    # 3 explored tiles out of 8 walkable (< 0.5) -> HIGH uncertainty
    assert fv.fog_uncertainty is FogUncertaintyBucket.HIGH
    assert fv.get(FeatureName.GHOST_DISTANCE) == "CRITICAL"
    assert fv.to_dict()["auction_item_type"] == "OFFENSIVE"

    sonar_obs = _sample_observation(sonar_active=True)
    assert discretize_features(sonar_obs).fog_uncertainty is FogUncertaintyBucket.LOW


def test_json_round_trip_serialization() -> None:
    obs = _sample_observation()
    fv = discretize_features(obs)
    trace = ID3DecisionTrace(
        tree_id="tree_gen1_predator",
        generation=1,
        profile=BehaviorProfile.PREDATOR,
        features=fv,
        steps=(
            DecisionStepTrace(
                node_id=0,
                attribute="ghost_distance",
                observed_value="CRITICAL",
                branch_taken="TRUE",
                entropy=1.5,
                samples=40,
                info_gain=0.45,
                operator="==",
                split_value="CRITICAL",
            ),
        ),
        predicted_class=DecisionClass.FLEE_MINIMAX,
        confidence=0.9,
        leaf_distribution={"FLEE_MINIMAX": 9, "EXPLORE_ASTAR": 1},
    )
    bid = Bid(agent_id="pacman_0", auction_id="auc_30", amount=40.0)
    action = AgentAction(
        move=Direction.EAST,
        bid=bid,
        planned_path=(Position(1, 1), Position(1, 2)),
        decision_class=DecisionClass.FLEE_MINIMAX,
        id3_trace=trace,
        algorithm_used=SearchAlgorithm.MINIMAX_AB.value,
    )
    result = AuctionResult(
        auction_id="auc_30",
        auction_type=AuctionType.VICKREY,
        item_type=ItemType.POWER_PELLET,
        winner_id="pacman_0",
        clearing_price=32.0,
        winning_bid=40.0,
        second_price=32.0,
        all_bids_count=2,
        resolved_turn=30,
        bids=(bid,),
    )
    tick = TelemetryTick(
        match_id="m_001",
        turn=30,
        total_money_supply=180.0,
        remaining_coins=12,
        agents=(
            AgentTelemetrySnapshot(
                agent_id="pacman_0",
                profile=BehaviorProfile.PREDATOR,
                position=Position(1, 1),
                alive=True,
                wallet=60.0,
                lives=3,
                turns_survived=30,
                score=compute_score(60.0, 30, 3),
                grace_shield_turns=0,
                power_pellet_turns=0,
                sonar_turns=0,
                emp_turns=0,
                move=action.move,
                planned_path=action.planned_path,
                decision_class=action.decision_class,
                id3_trace=trace,
                explored_count=3,
                visible_tiles=frozenset({Position(1, 1), Position(1, 2)}),
            ),
        ),
        ghosts=(
            GhostTelemetrySnapshot(
                ghost_id="ghost_0",
                position=Position(2, 1),
                mode=GhostMode.CHASE,
                frightened=False,
            ),
        ),
        auction_order_book=AuctionOrderBook(
            auction_id="auc_30",
            auction_type=AuctionType.VICKREY,
            item_type=ItemType.POWER_PELLET,
            reserve_price=30.0,
            current_price=30.0,
            status=AuctionStatus.CLEARED,
            bids=(bid,),
            result=result,
        ),
        events=obs.recent_events,
    )
    log_record = DecisionLogRecord(
        match_id="m_001",
        generation=1,
        turn=30,
        agent_id="pacman_0",
        profile=BehaviorProfile.PREDATOR,
        features=fv,
        original_decision=DecisionClass.FLEE_MINIMAX,
        adjusted_decision=DecisionClass.FLEE_MINIMAX,
        was_relabeled=False,
        pre_score=99.0,
        post_score=115.0,
        realized_roi=0.25,
        item_type=ItemType.POWER_PELLET,
        clearing_price=32.0,
    )
    summary = MatchSummary(
        match_id="m_001",
        generation=1,
        seed=42,
        layout_name="cyber_arena",
        total_turns=30,
        winner_id="pacman_0",
        top_quartile_agent_ids=("pacman_0",),
        standings=(
            AgentMatchStanding(
                rank=1,
                agent_id="pacman_0",
                profile=BehaviorProfile.PREDATOR,
                final_wallet=60.0,
                turns_survived=30,
                remaining_lives=3,
                final_score=99.0,
            ),
        ),
        auction_history=(result,),
        duration_ms=4.2,
    )

    for payload in (tick, trace, log_record, summary):
        dumped = dumps_contract(payload)
        parsed = json.loads(dumped)
        assert isinstance(parsed, dict)
        assert json.loads(json.dumps(payload, cls=ContractJSONEncoder)) == parsed

    # Position-keyed mapping deterministic serialization
    pos_map = MappingProxyType({Position(10, 0): 1, Position(2, 0): 2})
    serialized_map = to_json_dict(pos_map)
    assert list(serialized_map.keys()) == ["2,0", "10,0"]

    with pytest.raises(TypeError):
        to_json_dict(object())


def test_recursive_metadata_freezing() -> None:
    nested = {
        "agents": ["a", "b"],
        "inner": {"k": [1, 2]},
        "tags": {"x"},
        "nested_t": (([1, 2],),),
    }
    ev = GameEvent(event_type=EventType.MATCH_STARTED, turn=0, metadata=nested)
    nested["agents"].append("HACKED")  # type: ignore[attr-defined]
    nested["inner"]["k"].append(99)  # type: ignore[attr-defined]
    nested["nested_t"][0][0].append(999)  # type: ignore[attr-defined]
    assert ev.metadata["agents"] == ("a", "b")
    assert isinstance(ev.metadata["inner"], MappingProxyType)
    assert ev.metadata["inner"]["k"] == (1, 2)
    assert isinstance(ev.metadata["tags"], frozenset)
    assert ev.metadata["nested_t"] == (((1, 2),),)
    with pytest.raises(TypeError):
        ev.metadata["inner"]["k"] = (3,)  # type: ignore[index]


def test_v2_contracts_immutability_anti_cheat_and_serialization() -> None:
    cfg = GameConfig()
    assert cfg.liquidity_tax_rate == 0.0
    assert cfg.ghost_pressure_start_turn == 0
    assert cfg.mcts_simulations == 48
    assert SearchAlgorithm.MCTS.value == "MCTS"
    assert EventType.LIQUIDITY_TAX_APPLIED.value == "LIQUIDITY_TAX_APPLIED"

    with pytest.raises(ValueError):
        GameConfig(liquidity_tax_rate=1.5)
    with pytest.raises(ValueError):
        GameConfig(mcts_simulations=0)

    # BeliefHeatmap probability validation & immutability
    hm = BeliefHeatmap(
        agent_id="pacman_0",
        ghost_probabilities={Position(2, 3): 0.7, Position(2, 4): 0.3},
        rival_probabilities={Position(1, 3): 1.0},
        entropy=0.881,
        turn=10,
    )
    assert isinstance(hm.ghost_probabilities, MappingProxyType)
    with pytest.raises(FrozenInstanceError):
        hm.entropy = 0.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        BeliefHeatmap(agent_id="p0", ghost_probabilities={Position(1, 1): 1.5})

    # HumanCommand validation
    cmd = HumanCommand(agent_id="pacman_0", move=Direction.NORTH, bid_amount=25.0, seq=1)
    assert cmd.move is Direction.NORTH
    with pytest.raises(ValueError):
        HumanCommand(agent_id="pacman_0", bid_amount=-1.0)

    # TreeVisualPayload & ReplayFrame / ReplayMetadata JSON round-trip
    node0 = TreeVisualNode(
        node_id=0,
        is_leaf=False,
        depth=0,
        samples=20,
        entropy=1.0,
        info_gain=0.5,
        split_attribute="ghost_distance",
        class_counts={"EXPLORE_ASTAR": 12, "FLEE_MINIMAX": 8},
        label="ghost_distance?",
        x=0.5,
        y=0.1,
        active=True,
    )
    node1 = TreeVisualNode(
        node_id=1,
        is_leaf=True,
        depth=1,
        samples=8,
        entropy=0.0,
        prediction=DecisionClass.FLEE_MINIMAX,
        majority_class=DecisionClass.FLEE_MINIMAX,
        label="LEAF: FLEE_MINIMAX",
        parent_id=0,
        edge_label="CRITICAL",
        x=0.25,
        y=0.9,
        active=True,
    )
    edge = TreeVisualEdge(source_id=0, target_id=1, branch_label="CRITICAL", samples=8, active=True)
    tree_payload = TreeVisualPayload(
        tree_id="t_v2",
        generation=3,
        profile=BehaviorProfile.SPECULATOR,
        nodes=(node0, node1),
        edges=(edge,),
        active_node_ids=(0, 1),
        active_edge_keys=(edge.edge_key,),
        predicted_class=DecisionClass.FLEE_MINIMAX,
        confidence=1.0,
    )
    assert tree_payload.node_count == 2
    assert tree_payload.max_depth == 1
    assert edge.edge_key == "0->1"

    obs = _sample_observation()
    tick = TelemetryTick(
        match_id="m_v2",
        turn=10,
        total_money_supply=120.0,
        remaining_coins=4,
        agents=(
            AgentTelemetrySnapshot(
                agent_id="pacman_0",
                profile=BehaviorProfile.SPECULATOR,
                position=Position(1, 1),
                alive=True,
                wallet=60.0,
                lives=3,
                turns_survived=10,
                score=compute_score(60.0, 10, 3),
                grace_shield_turns=0,
                power_pellet_turns=0,
                sonar_turns=0,
                emp_turns=0,
                move=Direction.EAST,
                belief_heatmap=hm,
            ),
        ),
        ghosts=(),
    )
    meta = ReplayMetadata(match_id="m_v2", layout=obs.static_layout, config=cfg, total_frames=1)
    frame = ReplayFrame(
        match_id="m_v2",
        turn=10,
        tick=tick,
        frame_index=0,
        remaining_coin_positions=frozenset({Position(1, 2)}),
        ghost_pressure_tier=1,
        liquidity_tax_collected=2.5,
        is_terminal=False,
    )
    for payload in (hm, cmd, tree_payload, meta, frame):
        parsed = json.loads(dumps_contract(payload))
        assert isinstance(parsed, dict)

    # Anti-cheat: AgentObservation rejects rival LIQUIDITY_TAX_APPLIED & private nested metadata
    with pytest.raises(ValueError):
        AgentObservation(
            turn=10,
            self_state=obs.self_state,
            static_layout=obs.static_layout,
            visible_coins=obs.visible_coins,
            visible_agents=obs.visible_agents,
            visible_ghosts=obs.visible_ghosts,
            explored_tiles=obs.explored_tiles,
            visibility_radius=4,
            sonar_active=False,
            public_auction=None,
            market_avg_price=30.0,
            recent_events=(
                GameEvent(
                    event_type=EventType.LIQUIDITY_TAX_APPLIED,
                    turn=10,
                    agent_id="pacman_1",
                ),
            ),
        )
    with pytest.raises(ValueError):
        AgentObservation(
            turn=10,
            self_state=obs.self_state,
            static_layout=obs.static_layout,
            visible_coins=obs.visible_coins,
            visible_agents=obs.visible_agents,
            visible_ghosts=obs.visible_ghosts,
            explored_tiles=obs.explored_tiles,
            visibility_radius=4,
            sonar_active=False,
            public_auction=None,
            market_avg_price=30.0,
            recent_events=(
                GameEvent(
                    event_type=EventType.COIN_COLLECTED,
                    turn=10,
                    agent_id="pacman_1",
                    metadata={"nested": {"wallet": 99.0}},
                ),
            ),
        )
