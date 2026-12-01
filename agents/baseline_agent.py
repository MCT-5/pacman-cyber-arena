"""Baseline Cyber-Arena agent connecting ID3 brain traces, search, and auction bidding."""

from __future__ import annotations

import math
from types import MappingProxyType

from core.contracts import (
    AgentAction,
    AgentObservation,
    AuctionType,
    BehaviorProfile,
    Bid,
    DecisionClass,
    DecisionTreeProtocol,
    Direction,
    FeatureVector,
    FogUncertaintyBucket,
    GameConfig,
    ITEM_CATALOG,
    ItemType,
    PathPlannerProtocol,
    Position,
    PublicAuctionState,
    SearchAlgorithm,
    discretize_features,
)

_PROFILE_ITEM_WEIGHTS: MappingProxyType[BehaviorProfile, MappingProxyType[ItemType, float]] = MappingProxyType({
    BehaviorProfile.PREDATOR: MappingProxyType({
        ItemType.POWER_PELLET: 1.75,
        ItemType.GHOST_BRIBE: 1.55,
        ItemType.EMP_SABOTAGE: 1.50,
        ItemType.EXTRA_LIFE: 1.30,
        ItemType.SONAR_RADAR: 1.15,
    }),
    BehaviorProfile.SPECULATOR: MappingProxyType({
        ItemType.POWER_PELLET: 1.55,
        ItemType.GHOST_BRIBE: 1.45,
        ItemType.EMP_SABOTAGE: 1.50,
        ItemType.EXTRA_LIFE: 1.60,
        ItemType.SONAR_RADAR: 1.40,
    }),
    BehaviorProfile.SURVIVOR: MappingProxyType({
        ItemType.POWER_PELLET: 1.35,
        ItemType.GHOST_BRIBE: 1.50,
        ItemType.EMP_SABOTAGE: 1.20,
        ItemType.EXTRA_LIFE: 1.85,
        ItemType.SONAR_RADAR: 1.45,
    }),
    BehaviorProfile.BALANCED: MappingProxyType({
        ItemType.POWER_PELLET: 1.50,
        ItemType.GHOST_BRIBE: 1.40,
        ItemType.EMP_SABOTAGE: 1.35,
        ItemType.EXTRA_LIFE: 1.55,
        ItemType.SONAR_RADAR: 1.35,
    }),
})


class BaselineCyberAgent:
    """Stateless policy agent combining ID3 decision trees, path planning, and bidding."""

    __slots__ = (
        "_agent_id",
        "_profile",
        "_brain",
        "_planner",
        "_config",
        "_minimax_depth",
        "_aggressive_bid_factor",
        "_conservative_bid_factor",
    )

    def __init__(
        self,
        agent_id: str,
        profile: BehaviorProfile,
        brain: DecisionTreeProtocol,
        planner: PathPlannerProtocol,
        config: GameConfig | None = None,
        minimax_depth: int = 3,
        aggressive_bid_factor: float = 0.70,
        conservative_bid_factor: float = 0.35,
    ) -> None:
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        if minimax_depth < 1:
            raise ValueError(f"minimax_depth must be >= 1, got {minimax_depth}")
        if not math.isfinite(aggressive_bid_factor) or aggressive_bid_factor < 0.0:
            raise ValueError("aggressive_bid_factor must be finite and non-negative")
        if not math.isfinite(conservative_bid_factor) or conservative_bid_factor < 0.0:
            raise ValueError("conservative_bid_factor must be finite and non-negative")

        self._agent_id = agent_id
        self._profile = BehaviorProfile(profile)
        self._brain = brain
        self._planner = planner
        self._config = config if config is not None else GameConfig()
        self._minimax_depth = int(minimax_depth)
        self._aggressive_bid_factor = float(aggressive_bid_factor)
        self._conservative_bid_factor = float(conservative_bid_factor)

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def profile(self) -> BehaviorProfile:
        return self._profile

    def decide(self, observation: AgentObservation) -> AgentAction:
        """Select a legal movement direction and optional auction bid from observation."""
        features = discretize_features(observation, self._config)
        trace = self._brain.predict(features)
        decision_class = trace.predicted_class

        if not observation.self_state.alive:
            return AgentAction(
                move=Direction.STOP,
                bid=None,
                planned_path=(),
                decision_class=decision_class,
                id3_trace=trace,
                algorithm_used=SearchAlgorithm.NONE.value,
            )

        move, planned_path, algorithm_used = self._plan_move(observation, decision_class)
        bid = self._compute_bid(observation, features, decision_class)

        return AgentAction(
            move=move,
            bid=bid,
            planned_path=planned_path,
            decision_class=decision_class,
            id3_trace=trace,
            algorithm_used=algorithm_used,
        )

    def _plan_move(
        self,
        observation: AgentObservation,
        decision_class: DecisionClass,
    ) -> tuple[Direction, tuple[Position, ...], str]:
        self_pos = observation.self_state.position
        visible_ghosts = observation.visible_ghosts
        min_ghost_dist = (
            min(self_pos.manhattan_distance(g.position) for g in visible_ghosts)
            if visible_ghosts
            else None
        )

        use_minimax = (
            min_ghost_dist is not None
            and min_ghost_dist <= self._config.minimax_trigger_distance
        ) or (
            decision_class in (DecisionClass.FLEE_MINIMAX, DecisionClass.HUNT_POWER)
            and bool(visible_ghosts)
        )

        if use_minimax:
            move, planned_path = self._planner.minimax_move(
                observation, depth=self._minimax_depth
            )
            algorithm_used = SearchAlgorithm.MINIMAX_AB.value
        else:
            coin_pool = (
                observation.visible_coins
                if observation.visible_coins
                else observation.remembered_coins
            )
            move = Direction.STOP
            planned_path = ()
            algorithm_used = SearchAlgorithm.BFS.value

            if coin_pool:
                target = min(
                    coin_pool,
                    key=lambda pos: (
                        self_pos.manhattan_distance(pos),
                        pos.row,
                        pos.col,
                    ),
                )
                move, planned_path = self._planner.astar_path(observation, target)
                algorithm_used = SearchAlgorithm.ASTAR.value

            if not coin_pool or move is Direction.STOP:
                move, planned_path = self._planner.bfs_explore(observation)
                algorithm_used = SearchAlgorithm.BFS.value

        legal = observation.legal_directions
        if legal:
            if move not in legal:
                move = legal[0]
        else:
            move = Direction.STOP

        return move, planned_path, algorithm_used

    def _compute_item_valuation(
        self,
        auction: PublicAuctionState,
        observation: AgentObservation,
        features: FeatureVector,
    ) -> float:
        item_type = auction.item_type
        base_price = float(ITEM_CATALOG[item_type].base_price)
        profile_mult = _PROFILE_ITEM_WEIGHTS[self._profile][item_type]

        context_mult = 1.0
        lives = observation.self_state.lives
        if item_type is ItemType.EXTRA_LIFE:
            if lives <= self._config.low_life_threshold:
                context_mult *= 1.50
            elif lives <= 2:
                context_mult *= 1.15
        if (
            item_type is ItemType.SONAR_RADAR
            and features.fog_uncertainty is FogUncertaintyBucket.HIGH
        ):
            context_mult *= 1.30
        if item_type is ItemType.POWER_PELLET and observation.visible_ghosts:
            context_mult *= 1.25
        if item_type is ItemType.GHOST_BRIBE and observation.visible_ghosts:
            context_mult *= 1.20
        if item_type is ItemType.EMP_SABOTAGE and observation.visible_agents:
            context_mult *= 1.15

        inflation = max(0.5, float(auction.inflation_multiplier))
        return base_price * inflation * profile_mult * context_mult

    def _resolve_bid_factor(
        self,
        auction: PublicAuctionState,
        observation: AgentObservation,
        decision_class: DecisionClass,
    ) -> float | None:
        if decision_class is DecisionClass.AGGRESSIVE_BID:
            return self._aggressive_bid_factor
        if decision_class is DecisionClass.CONSERVATIVE_BID:
            return self._conservative_bid_factor

        item_type = auction.item_type
        is_high_priority_survival = (
            item_type is ItemType.EXTRA_LIFE
            and observation.self_state.lives <= self._config.low_life_threshold + 1
        )
        is_high_priority_power = item_type is ItemType.POWER_PELLET and (
            decision_class is DecisionClass.HUNT_POWER
            or bool(observation.visible_ghosts)
        )
        is_high_priority_bribe = (
            item_type is ItemType.GHOST_BRIBE
            and decision_class is DecisionClass.FLEE_MINIMAX
        )

        if is_high_priority_survival or is_high_priority_power or is_high_priority_bribe:
            return self._conservative_bid_factor
        return None

    def _compute_bid(
        self,
        observation: AgentObservation,
        features: FeatureVector,
        decision_class: DecisionClass,
    ) -> Bid | None:
        auction = observation.public_auction
        if auction is None:
            return None

        bid_factor = self._resolve_bid_factor(auction, observation, decision_class)
        if bid_factor is None or bid_factor <= 0.0:
            return None

        valuation = self._compute_item_valuation(auction, observation, features)
        reserve = float(auction.reserve_price)
        wallet = float(observation.self_state.wallet)

        if valuation < reserve:
            return None

        surplus = max(0.0, valuation - reserve)
        scaled_limit = reserve + bid_factor * surplus

        if auction.auction_type is AuctionType.VICKREY:
            bid_amt = round(scaled_limit, 2)
            if reserve <= bid_amt <= wallet:
                return Bid(
                    agent_id=self._agent_id,
                    auction_id=auction.auction_id,
                    amount=bid_amt,
                    accept_dutch=False,
                )
            return None

        # AuctionType.DUTCH
        current_price = float(auction.current_price)
        bid_amt = round(current_price, 2)
        effective_ceiling = min(valuation, scaled_limit)
        if current_price <= valuation and current_price <= effective_ceiling and wallet >= max(current_price, bid_amt):
            return Bid(
                agent_id=self._agent_id,
                auction_id=auction.auction_id,
                amount=bid_amt,
                accept_dutch=True,
            )
        return None
