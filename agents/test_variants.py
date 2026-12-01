"""Unit and anti-cheat isolation tests for all 4 competitive agent variants."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from agents import (
    VARIANT_CLASSES,
    AdaptiveHybridAgent,
    AggressivePredatorAgent,
    EconomicSpeculatorAgent,
    InfoSabotageTacticianAgent,
)
from core.contracts import (
    AgentAction,
    AgentObservation,
    AgentProtocol,
    AuctionStatus,
    AuctionType,
    BehaviorProfile,
    DecisionClass,
    DecisionStepTrace,
    Direction,
    FeatureVector,
    GameConfig,
    ID3DecisionTrace,
    ItemCategory,
    ItemType,
    Position,
    PublicAuctionState,
    SearchAlgorithm,
    SelfAgentState,
    StaticMazeLayout,
    VisibleAgentInfo,
    VisibleGhostInfo,
    discretize_features,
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
    assert len(VARIANT_CLASSES) == 4
    planner = _RecordingPlanner()
    for name, (cls, profile) in VARIANT_CLASSES.items():
        brain = _StubBrain(DecisionClass.EXPLORE_ASTAR, profile)
        agent = cls(name, profile, brain, planner, GameConfig())
        assert isinstance(agent, AgentProtocol)
        assert agent.agent_id == name
        assert agent.profile is profile
        for forbidden in ("wallet", "lives", "position"):
            assert not hasattr(agent, forbidden)

    # AST import isolation check on variant_1..variant_4
    agents_dir = Path(__file__).resolve().parent
    forbidden = {"engine", "market", "brain", "telemetry", "arena", "main"}
    stdlib = set(sys.stdlib_module_names)
    for idx in range(1, 5):
        p = agents_dir / f"variant_{idx}.py"
        assert p.is_file()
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
