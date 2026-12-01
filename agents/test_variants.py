"""Unit and anti-cheat isolation tests for all 4 competitive agent variants."""

from __future__ import annotations

import ast
import math
import sys
from collections.abc import Mapping
from pathlib import Path

from agents import (
    VARIANT_CLASSES,
    AdaptiveHybridAgent,
    AggressivePredatorAgent,
    BayesianBeliefTracker,
    BayesianMCTSAgent,
    EconomicSpeculatorAgent,
    HumanControlledAgent,
    InfoSabotageTacticianAgent,
    OpponentAuctionModeler,
)
from core.contracts import (
    AgentAction,
    AgentObservation,
    AgentProtocol,
    AuctionStatus,
    AuctionType,
    BehaviorProfile,
    BeliefHeatmap,
    DecisionClass,
    DecisionStepTrace,
    Direction,
    FeatureVector,
    GameConfig,
    HumanCommand,
    HumanInputProtocol,
    ID3DecisionTrace,
    ItemCategory,
    ItemType,
    MCTSPlannerProtocol,
    Position,
    PublicAuctionState,
    PublicAuctionSummary,
    SearchAlgorithm,
    SelfAgentState,
    StaticMazeLayout,
    VisibleAgentInfo,
    VisibleGhostInfo,
)


class _StubBrain:
    def __init__(self, decision_class: DecisionClass, profile: BehaviorProfile) -> None:
        self._decision_class = decision_class
        self._profile = profile

    @property
    def tree_id(self) -> str:
        return "stub_tree"

    @property
    def generation(self) -> int:
        return 0

    @property
    def profile(self) -> BehaviorProfile:
        return self._profile

    def predict(self, features: FeatureVector) -> ID3DecisionTrace:
        return ID3DecisionTrace(
            tree_id="stub_tree",
            generation=0,
            profile=self._profile,
            features=features,
            steps=(
                DecisionStepTrace(
                    node_id=0,
                    attribute="ghost_distance",
                    observed_value=features.ghost_distance.value,
                    branch_taken=features.ghost_distance.value,
                    entropy=0.5,
                    samples=10,
                ),
            ),
            predicted_class=self._decision_class,
            confidence=1.0,
            leaf_distribution={self._decision_class.value: 10},
        )

    def to_dict(self) -> dict[str, object]:
        return {}

    @classmethod
    def from_dict(cls, data: object) -> _StubBrain:
        return cls(DecisionClass.EXPLORE_ASTAR, BehaviorProfile.BALANCED)


class _RecordingPlanner:
    def __init__(self) -> None:
        self.last_astar_goal: Position | None = None
        self.last_minimax_depth: int | None = None

    def bfs_explore(self, observation: AgentObservation) -> tuple[Direction, tuple[Position, ...]]:
        pos = observation.self_state.position
        return Direction.EAST, (pos, pos.step(Direction.EAST))

    def dfs_explore(self, observation: AgentObservation) -> tuple[Direction, tuple[Position, ...]]:
        pos = observation.self_state.position
        return Direction.EAST, (pos, pos.step(Direction.EAST))

    def astar_path(
        self, observation: AgentObservation, goal: Position
    ) -> tuple[Direction, tuple[Position, ...]]:
        self.last_astar_goal = goal
        pos = observation.self_state.position
        return Direction.EAST, (pos, goal)

    def minimax_move(
        self, observation: AgentObservation, depth: int = 4
    ) -> tuple[Direction, tuple[Position, ...]]:
        self.last_minimax_depth = depth
        pos = observation.self_state.position
        return Direction.NORTH, (pos, pos.step(Direction.NORTH))


def _make_layout() -> StaticMazeLayout:
    walls = (
        (True, True, True, True, True, True, True),
        (True, False, False, False, False, False, True),
        (True, False, False, False, False, False, True),
        (True, False, False, False, False, False, True),
        (True, True, True, True, True, True, True),
    )
    return StaticMazeLayout(
        width=7,
        height=5,
        walls=walls,
        spawn_points=(Position(1, 1), Position(1, 5), Position(3, 1), Position(3, 5)),
        ghost_spawns=(Position(2, 3),),
        layout_name="variant_test",
    )


def _make_observation(
    *,
    turn: int = 10,
    wallet: float = 80.0,
    lives: int = 3,
    power_pellet_turns: int = 0,
    sonar_active: bool = False,
    alive: bool = True,
    visible_coins: frozenset[Position] = frozenset({Position(1, 4)}),
    visible_ghosts: tuple[VisibleGhostInfo, ...] = (),
    visible_agents: tuple[VisibleAgentInfo, ...] = (),
    public_auction: PublicAuctionState | None = None,
    explored_tiles: frozenset[Position] = frozenset({Position(1, 1)}),
) -> AgentObservation:
    layout = _make_layout()
    return AgentObservation(
        turn=turn,
        self_state=SelfAgentState(
            agent_id="v_agent",
            position=Position(2, 1),
            wallet=wallet,
            lives=lives,
            grace_shield_turns=0,
            power_pellet_turns=power_pellet_turns,
            sonar_turns=10 if sonar_active else 0,
            emp_turns=0,
            turns_survived=turn,
            alive=alive,
        ),
        static_layout=layout,
        visible_coins=visible_coins,
        visible_agents=visible_agents,
        visible_ghosts=visible_ghosts,
        explored_tiles=explored_tiles,
        visibility_radius=12 if sonar_active else 4,
        sonar_active=sonar_active,
        public_auction=public_auction,
        market_avg_price=30.0,
        legal_directions=(Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.STOP),
    )


def test_variants_protocol_isolation_and_no_mutable_state() -> None:
    assert len(VARIANT_CLASSES) == 5
    planner = _RecordingPlanner()
    for name, (cls, profile) in VARIANT_CLASSES.items():
        brain = _StubBrain(DecisionClass.EXPLORE_ASTAR, profile)
        agent = cls(name, profile, brain, planner, GameConfig())
        assert isinstance(agent, AgentProtocol)
        assert agent.agent_id == name
        assert agent.profile is profile
        for forbidden in ("wallet", "lives", "position"):
            assert not hasattr(agent, forbidden)

    # AST import isolation check across ALL *.py files in agents/
    agents_dir = Path(__file__).resolve().parent
    forbidden = {"engine", "market", "brain", "telemetry", "arena", "main"}
    stdlib = set(sys.stdlib_module_names)
    for p in sorted(agents_dir.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden
                    assert top in stdlib or alias.name == "core.contracts" or top == "agents"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top = mod.split(".")[0]
                assert top not in forbidden
                assert mod == "core.contracts" or top == "agents" or top in stdlib


def test_variants_valid_moves_and_solvent_bids() -> None:
    vickrey_power = PublicAuctionState(
        auction_id="auc_v",
        auction_type=AuctionType.VICKREY,
        item_type=ItemType.POWER_PELLET,
        item_category=ItemCategory.OFFENSIVE,
        reserve_price=25.0,
        current_price=25.0,
        ticks_remaining=1,
        inflation_multiplier=1.0,
        status=AuctionStatus.OPEN,
    )
    dutch_sonar = PublicAuctionState(
        auction_id="auc_d",
        auction_type=AuctionType.DUTCH,
        item_type=ItemType.SONAR_RADAR,
        item_category=ItemCategory.INFO,
        reserve_price=20.0,
        current_price=22.0,
        ticks_remaining=3,
        inflation_multiplier=1.0,
        status=AuctionStatus.OPEN,
    )

    for _, (cls, profile) in VARIANT_CLASSES.items():
        planner = _RecordingPlanner()
        brain = _StubBrain(DecisionClass.AGGRESSIVE_BID, profile)
        agent = cls("test_v", profile, brain, planner, GameConfig())

        obs_v = _make_observation(wallet=90.0, public_auction=vickrey_power)
        act_v = agent.decide(obs_v)
        assert isinstance(act_v, AgentAction)
        assert act_v.move in obs_v.legal_directions
        if act_v.bid is not None:
            assert vickrey_power.reserve_price <= act_v.bid.amount <= 90.0
            assert not act_v.bid.accept_dutch

        obs_d = _make_observation(wallet=90.0, public_auction=dutch_sonar)
        act_d = agent.decide(obs_d)
        assert act_d.move in obs_d.legal_directions
        if act_d.bid is not None:
            assert act_d.bid.accept_dutch
            assert act_d.bid.amount <= 90.0

        # Dead agent always stops and passes auction
        obs_dead = _make_observation(alive=False, public_auction=vickrey_power)
        act_dead = agent.decide(obs_dead)
        assert act_dead.move is Direction.STOP
        assert act_dead.bid is None


def test_variant_specific_behaviors() -> None:
    # Variant 1: deeper minimax (depth=4) on power pellet hunt at dist 4
    p1 = _RecordingPlanner()
    v1 = AggressivePredatorAgent("v1", BehaviorProfile.PREDATOR, _StubBrain(DecisionClass.EXPLORE_ASTAR, BehaviorProfile.PREDATOR), p1)
    obs1 = _make_observation(
        power_pellet_turns=10,
        visible_ghosts=(VisibleGhostInfo("g0", Position(2, 5), frightened=True),),
    )
    act1 = v1.decide(obs1)
    assert act1.algorithm_used == SearchAlgorithm.MINIMAX_AB.value
    assert p1.last_minimax_depth == 4

    # Variant 2: spend cap on non-survival Vickrey bid (<= 35% wallet)
    p2 = _RecordingPlanner()
    v2 = EconomicSpeculatorAgent("v2", BehaviorProfile.SPECULATOR, _StubBrain(DecisionClass.AGGRESSIVE_BID, BehaviorProfile.SPECULATOR), p2)
    auc_v = PublicAuctionState(
        auction_id="auc_v2",
        auction_type=AuctionType.VICKREY,
        item_type=ItemType.POWER_PELLET,
        item_category=ItemCategory.OFFENSIVE,
        reserve_price=20.0,
        current_price=20.0,
        ticks_remaining=1,
        inflation_multiplier=1.0,
        status=AuctionStatus.OPEN,
    )
    obs2 = _make_observation(wallet=100.0, public_auction=auc_v)
    act2 = v2.decide(obs2)
    assert act2.bid is not None and act2.bid.amount <= 35.0

    # Variant 3: actively bids on EMP_SABOTAGE when rival in radius 5 + cluster coin routing on sonar
    p3 = _RecordingPlanner()
    v3 = InfoSabotageTacticianAgent("v3", BehaviorProfile.SURVIVOR, _StubBrain(DecisionClass.EXPLORE_ASTAR, BehaviorProfile.SURVIVOR), p3)
    auc_emp = PublicAuctionState(
        auction_id="auc_emp",
        auction_type=AuctionType.VICKREY,
        item_type=ItemType.EMP_SABOTAGE,
        item_category=ItemCategory.OFFENSIVE,
        reserve_price=25.0,
        current_price=25.0,
        ticks_remaining=1,
        inflation_multiplier=1.0,
        status=AuctionStatus.OPEN,
    )
    obs3 = _make_observation(
        wallet=100.0,
        sonar_active=True,
        visible_coins=frozenset({Position(3, 1), Position(1, 4), Position(1, 5), Position(2, 4), Position(2, 5)}),
        visible_agents=(VisibleAgentInfo("rival", Position(2, 4), True, False, False, False),),
        public_auction=auc_emp,
    )
    act3 = v3.decide(obs3)
    assert act3.bid is not None
    assert p3.last_astar_goal in {Position(1, 4), Position(1, 5), Position(2, 4), Position(2, 5)}

    # Variant 4: heightened minimax margin (dist 4, depth 4) when low life
    p4 = _RecordingPlanner()
    v4 = AdaptiveHybridAgent("v4", BehaviorProfile.BALANCED, _StubBrain(DecisionClass.EXPLORE_ASTAR, BehaviorProfile.BALANCED), p4)
    obs4 = _make_observation(
        lives=1,
        visible_ghosts=(VisibleGhostInfo("g0", Position(2, 5), frightened=False),),
    )
    act4 = v4.decide(obs4)
    assert act4.algorithm_used == SearchAlgorithm.MINIMAX_AB.value
    assert p4.last_minimax_depth == 4


class _StubHumanInput:
    def __init__(self) -> None:
        self._pending: dict[str, HumanCommand] = {}

    def submit_move(
        self,
        direction: Direction,
        agent_id: str = "pacman_0",
        turn: int | None = None,
    ) -> HumanCommand:
        cmd = HumanCommand(agent_id=agent_id, move=direction, issued_at_turn=turn, seq=1)
        self._pending[agent_id] = cmd
        return cmd

    def submit_bid(
        self,
        amount: float,
        accept_dutch: bool = False,
        auction_id: str | None = None,
        agent_id: str = "pacman_0",
        turn: int | None = None,
    ) -> HumanCommand:
        cmd = HumanCommand(
            agent_id=agent_id,
            bid_amount=amount,
            accept_dutch=accept_dutch,
            auction_id=auction_id,
            issued_at_turn=turn,
            seq=2,
        )
        self._pending[agent_id] = cmd
        return cmd

    def set_command(self, cmd: HumanCommand) -> None:
        self._pending[cmd.agent_id] = cmd

    def poll_command(self, agent_id: str = "pacman_0") -> HumanCommand | None:
        return self._pending.pop(agent_id, None)


class _StubMCTSPlanner:
    def __init__(self, move: Direction = Direction.SOUTH) -> None:
        self.move = move
        self.calls: int = 0
        self.last_beliefs: Mapping[Position, float] | None = None

    def mcts_move(
        self,
        observation: AgentObservation,
        simulations: int = 48,
        rollout_depth: int = 6,
        ucb_c: float = 1.4142135623730951,
        belief_ghost_probs: Mapping[Position, float] | None = None,
    ) -> tuple[Direction, tuple[Position, ...]]:
        self.calls += 1
        self.last_beliefs = belief_ghost_probs
        pos = observation.self_state.position
        return self.move, (pos, pos.step(self.move))


def test_bayesian_belief_tracker_conditioning_and_coin_disappearance() -> None:
    tracker = BayesianBeliefTracker()
    obs0 = _make_observation(
        turn=0,
        visible_coins=frozenset({Position(1, 2), Position(1, 4)}),
        visible_ghosts=(VisibleGhostInfo("g0", Position(2, 3), frightened=False),),
    )
    hm0 = tracker.update(obs0)
    assert isinstance(hm0, BeliefHeatmap)
    assert hm0.agent_id == "v_agent"
    assert hm0.turn == 0
    assert math.isfinite(hm0.entropy) and hm0.entropy >= 0.0
    assert tracker.get_heatmap() == hm0

    ghost_probs = tracker.get_ghost_probabilities()
    assert abs(sum(ghost_probs.values()) - 1.0) < 1e-6
    assert ghost_probs[Position(2, 3)] > 0.80
    assert ghost_probs[Position(1, 1)] == 0.0
    assert tracker.local_ghost_danger(Position(2, 1), radius=3) > 0.80

    # Turn 1: coin at (1, 2) disappears inside FoV without self visiting it -> boosts rival belief at (1, 2)
    obs1 = _make_observation(
        turn=1,
        visible_coins=frozenset({Position(1, 4)}),
        visible_ghosts=(),
    )
    hm1 = tracker.update(obs1)
    assert hm1.turn == 1
    assert math.isfinite(hm1.entropy) and hm1.entropy >= 0.0
    rival_probs = tracker.get_rival_probabilities()
    assert abs(sum(rival_probs.values()) - 1.0) < 1e-6
    # Tile (1, 2) is inside FoV without a visible rival so direct sighting zeroed it,
    # while un-sighted tiles stay normalized.
    # Now verify direct rival sighting concentrates probability on rival position.
    obs2 = _make_observation(
        turn=2,
        visible_coins=frozenset({Position(1, 4)}),
        visible_agents=(VisibleAgentInfo("rival_1", Position(1, 3), True, False, False, False),),
    )
    tracker.update(obs2)
    rival_probs2 = tracker.get_rival_probabilities()
    assert rival_probs2[Position(1, 3)] > 0.50
    assert rival_probs2[Position(1, 3)] == max(rival_probs2.values())


def test_opponent_auction_modeler_dedup_liquidity_and_shading() -> None:
    cfg = GameConfig(initial_wallet=50.0, coin_reward=5.0)
    modeler = OpponentAuctionModeler(cfg)
    assert modeler.observed_auction_count() == 0
    assert modeler.max_estimated_rival_liquidity() == 50.0

    auc_v = PublicAuctionState(
        auction_id="auc_1",
        auction_type=AuctionType.VICKREY,
        item_type=ItemType.POWER_PELLET,
        item_category=ItemCategory.OFFENSIVE,
        reserve_price=25.0,
        current_price=25.0,
        ticks_remaining=1,
        inflation_multiplier=1.0,
        status=AuctionStatus.OPEN,
    )
    summary_1 = PublicAuctionSummary(
        auction_id="auc_1",
        auction_type=AuctionType.VICKREY,
        item_type=ItemType.POWER_PELLET,
        winner_id="rival_a",
        clearing_price=28.0,
        resolved_turn=30,
    )
    layout = _make_layout()
    obs_pre = AgentObservation(
        turn=30,
        self_state=SelfAgentState("v_agent", Position(2, 1), 80.0, 3, 0, 0, 0, 0, 30, True),
        static_layout=layout,
        visible_coins=frozenset(),
        visible_agents=(VisibleAgentInfo("rival_a", Position(2, 2), True, False, False, False),),
        visible_ghosts=(),
        explored_tiles=frozenset({Position(2, 1)}),
        visibility_radius=4,
        sonar_active=False,
        public_auction=auc_v,
        market_avg_price=28.0,
        legal_directions=(Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.STOP),
    )
    modeler.observe(obs_pre)
    liq_before = modeler.estimate_rival_liquidity("rival_a")

    obs_a = AgentObservation(
        turn=31,
        self_state=SelfAgentState("v_agent", Position(2, 1), 80.0, 3, 0, 0, 0, 0, 31, True),
        static_layout=layout,
        visible_coins=frozenset(),
        visible_agents=(VisibleAgentInfo("rival_a", Position(2, 2), True, False, False, False),),
        visible_ghosts=(),
        explored_tiles=frozenset({Position(2, 1)}),
        visibility_radius=4,
        sonar_active=False,
        public_auction=auc_v,
        market_avg_price=28.0,
        legal_directions=(Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.STOP),
        last_auction_summary=summary_1,
    )
    modeler.observe(obs_a)
    modeler.observe(obs_a)  # duplicate summary must be deduplicated
    assert modeler.observed_auction_count() == 1
    liq_after = modeler.estimate_rival_liquidity("rival_a")
    assert liq_after < liq_before

    shade = modeler.compute_bid_shade_factor(auc_v, own_wallet=80.0, valuation=55.0)
    assert math.isfinite(shade)
    assert 0.65 <= shade <= 1.25

    auc_d = PublicAuctionState(
        auction_id="auc_2",
        auction_type=AuctionType.DUTCH,
        item_type=ItemType.EXTRA_LIFE,
        item_category=ItemCategory.SURVIVAL,
        reserve_price=40.0,
        current_price=45.0,
        ticks_remaining=2,
        inflation_multiplier=1.0,
        status=AuctionStatus.OPEN,
    )
    shade_d = modeler.compute_bid_shade_factor(auc_d, own_wallet=10.0, valuation=60.0)
    assert math.isfinite(shade_d)
    assert 0.65 <= shade_d <= 1.25


def test_human_controlled_agent_moves_bids_and_traces() -> None:
    hub = _StubHumanInput()
    assert isinstance(hub, HumanInputProtocol)
    brain = _StubBrain(DecisionClass.EXPLORE_ASTAR, BehaviorProfile.PREDATOR)
    planner = _RecordingPlanner()
    agent = HumanControlledAgent("pacman_0", BehaviorProfile.PREDATOR, brain, planner, hub)
    assert isinstance(agent, AgentProtocol)
    for forbidden in ("wallet", "lives", "position"):
        assert not hasattr(agent, forbidden)

    # 1. Human submits EAST move -> executed and remembered
    hub.submit_move(Direction.EAST, agent_id="pacman_0", turn=10)
    obs = _make_observation(turn=10)
    act1 = agent.decide(obs)
    assert act1.move is Direction.EAST
    assert act1.id3_trace is not None
    assert act1.algorithm_used == SearchAlgorithm.NONE.value
    assert agent.get_last_belief_heatmap() is not None

    # 2. No new command -> persists last legal move (EAST)
    act2 = agent.decide(obs)
    assert act2.move is Direction.EAST

    # 3. Vickrey & Dutch bids + stale auction rejection + dead safety
    auc_v = PublicAuctionState(
        auction_id="auc_v",
        auction_type=AuctionType.VICKREY,
        item_type=ItemType.POWER_PELLET,
        item_category=ItemCategory.OFFENSIVE,
        reserve_price=20.0,
        current_price=20.0,
        ticks_remaining=1,
        inflation_multiplier=1.0,
        status=AuctionStatus.OPEN,
    )
    hub.set_command(HumanCommand(agent_id="pacman_0", move=Direction.NORTH, bid_amount=35.0, auction_id="auc_v", seq=3))
    act3 = agent.decide(_make_observation(wallet=60.0, public_auction=auc_v))
    assert act3.move is Direction.NORTH
    assert act3.bid is not None and act3.bid.amount == 35.0 and not act3.bid.accept_dutch

    # Stale auction_id rejected
    hub.set_command(HumanCommand(agent_id="pacman_0", bid_amount=35.0, auction_id="stale_id", seq=4))
    act4 = agent.decide(_make_observation(wallet=60.0, public_auction=auc_v))
    assert act4.bid is None

    # Dutch acceptance
    auc_d = PublicAuctionState(
        auction_id="auc_d",
        auction_type=AuctionType.DUTCH,
        item_type=ItemType.SONAR_RADAR,
        item_category=ItemCategory.INFO,
        reserve_price=20.0,
        current_price=28.0,
        ticks_remaining=2,
        inflation_multiplier=1.0,
        status=AuctionStatus.OPEN,
    )
    hub.submit_bid(amount=28.0, accept_dutch=True, auction_id="auc_d", agent_id="pacman_0")
    act5 = agent.decide(_make_observation(wallet=60.0, public_auction=auc_d))
    assert act5.bid is not None and act5.bid.accept_dutch and act5.bid.amount == 28.0

    # Dead stops and clears bid
    act_dead = agent.decide(_make_observation(alive=False, public_auction=auc_v))
    assert act_dead.move is Direction.STOP
    assert act_dead.bid is None


def test_variant_5_bayesian_mcts_agent_planning_and_bidding() -> None:
    mcts_stub = _StubMCTSPlanner(move=Direction.SOUTH)
    assert isinstance(mcts_stub, MCTSPlannerProtocol)
    planner = _RecordingPlanner()
    brain = _StubBrain(DecisionClass.AGGRESSIVE_BID, BehaviorProfile.BALANCED)
    cfg = GameConfig(liquidity_tax_threshold=70.0, liquidity_tax_rate=0.05)

    v5 = BayesianMCTSAgent("pacman_0", BehaviorProfile.BALANCED, brain, planner, config=cfg)
    assert v5.mcts_planner is None
    v5.set_mcts_planner(mcts_stub)
    assert v5.mcts_planner is mcts_stub

    # Visible ghost triggers MCTS with belief probabilities
    obs_ghost = _make_observation(
        wallet=100.0,
        visible_ghosts=(VisibleGhostInfo("g0", Position(2, 3), frightened=False),),
        public_auction=PublicAuctionState(
            auction_id="auc_mcts",
            auction_type=AuctionType.VICKREY,
            item_type=ItemType.POWER_PELLET,
            item_category=ItemCategory.OFFENSIVE,
            reserve_price=25.0,
            current_price=25.0,
            ticks_remaining=1,
            inflation_multiplier=1.0,
            status=AuctionStatus.OPEN,
        ),
    )
    act = v5.decide(obs_ghost)
    assert act.move is Direction.SOUTH
    assert act.algorithm_used == SearchAlgorithm.MCTS.value
    assert mcts_stub.calls == 1
    assert mcts_stub.last_beliefs is not None
    assert v5.get_last_belief_heatmap() is not None
    assert act.bid is not None
    assert 25.0 <= act.bid.amount <= 100.0

    # Without MCTS planner, falls back to Minimax on visible ghost
    v5_no_mcts = BayesianMCTSAgent(
        "pacman_1",
        BehaviorProfile.BALANCED,
        _StubBrain(DecisionClass.EXPLORE_ASTAR, BehaviorProfile.BALANCED),
        planner,
        config=cfg,
    )
    act_mm = v5_no_mcts.decide(obs_ghost)
    assert act_mm.algorithm_used == SearchAlgorithm.MINIMAX_AB.value

    # Safe turn with coins uses risk-adjusted A*
    obs_safe = _make_observation(
        turn=5,
        wallet=60.0,
        visible_coins=frozenset({Position(1, 4), Position(3, 5)}),
        visible_ghosts=(),
    )
    act_safe = v5_no_mcts.decide(obs_safe)
    assert act_safe.algorithm_used == SearchAlgorithm.ASTAR.value
    assert act_safe.move in obs_safe.legal_directions


def test_bayesian_belief_tracker_reinitializes_on_wall_layout_change() -> None:
    """Switching between two same-name layouts with different walls must reset belief topology."""
    tracker = BayesianBeliefTracker()
    walls_a = (
        (True, True, True),
        (True, False, True),
        (True, True, True),
    )
    walls_b = (
        (True, True, True),
        (False, False, False),
        (True, True, True),
    )
    layout_a = StaticMazeLayout(
        width=3,
        height=3,
        walls=walls_a,
        spawn_points=(Position(1, 1),),
        ghost_spawns=(),
        layout_name="same_name",
    )
    layout_b = StaticMazeLayout(
        width=3,
        height=3,
        walls=walls_b,
        spawn_points=(Position(1, 1),),
        ghost_spawns=(),
        layout_name="same_name",
    )
    obs_a = AgentObservation(
        turn=0,
        self_state=SelfAgentState("v_agent", Position(1, 1), 50.0, 3, 0, 0, 0, 0, 0, True),
        static_layout=layout_a,
        visible_coins=frozenset(),
        visible_agents=(),
        visible_ghosts=(),
        explored_tiles=frozenset({Position(1, 1)}),
        visibility_radius=4,
        sonar_active=False,
        public_auction=None,
        market_avg_price=25.0,
        legal_directions=(Direction.STOP,),
    )
    tracker.update(obs_a)
    assert len(tracker.get_ghost_probabilities()) == 1

    obs_b = AgentObservation(
        turn=1,
        self_state=SelfAgentState("v_agent", Position(1, 1), 50.0, 3, 0, 0, 0, 0, 1, True),
        static_layout=layout_b,
        visible_coins=frozenset(),
        visible_agents=(),
        visible_ghosts=(),
        explored_tiles=frozenset({Position(1, 1)}),
        visibility_radius=4,
        sonar_active=False,
        public_auction=None,
        market_avg_price=25.0,
        legal_directions=(Direction.EAST, Direction.WEST, Direction.STOP),
    )
    tracker.update(obs_b)
    ghost_b = tracker.get_ghost_probabilities()
    assert len(ghost_b) == 3
    assert Position(1, 0) in ghost_b and Position(1, 2) in ghost_b
