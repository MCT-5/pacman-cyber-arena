"""AdaptiveHybridAgent variant combining dynamic survival margin/depth and inflation/turn-progress bidding."""

from __future__ import annotations

import math

from agents.baseline_agent import BaselineCyberAgent, _PROFILE_ITEM_WEIGHTS
from core.contracts import (
    AgentObservation,
    AuctionType,
    BehaviorProfile,
    Bid,
    DecisionClass,
    DecisionTreeProtocol,
    Direction,
    FeatureVector,
    GameConfig,
    ITEM_CATALOG,
    ItemCategory,
    ItemType,
    PathPlannerProtocol,
    Position,
    PublicAuctionState,
    SearchAlgorithm,
)


class AdaptiveHybridAgent(BaselineCyberAgent):
    """Adaptive hybrid agent with dynamic survival margins, depth scaling, and turn-progress bidding."""

    def __init__(
        self,
        agent_id: str,
        profile: BehaviorProfile,
        brain: DecisionTreeProtocol,
        planner: PathPlannerProtocol,
        config: GameConfig | None = None,
    ) -> None:
        super().__init__(
            agent_id,
            profile,
            brain,
            planner,
            config=config,
            minimax_depth=3,
            aggressive_bid_factor=0.72,
            conservative_bid_factor=0.36,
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

        lives = observation.self_state.lives
        low_life = lives <= self._config.low_life_threshold
        evasion_radius = 4 if low_life else 3

        use_minimax = (
            min_ghost_dist is not None
            and min_ghost_dist <= evasion_radius
        ) or (
            decision_class in (DecisionClass.FLEE_MINIMAX, DecisionClass.HUNT_POWER)
            and bool(visible_ghosts)
        )

        if use_minimax:
            depth = 4 if (low_life or (observation.self_state.power_pellet_turns > 0 and visible_ghosts)) else self._minimax_depth
            move, planned_path = self._planner.minimax_move(observation, depth=depth)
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
        progress = min(1.0, float(observation.turn) / max(1, self._config.max_turns))

        if item_type is ItemType.EXTRA_LIFE:
            if lives <= self._config.low_life_threshold:
                context_mult *= 2.10
            elif lives <= 2:
                context_mult *= 1.90
            if lives <= 2:
                base_price += 10.0 * lives

        if progress < 0.45:
            if item_type is ItemType.SONAR_RADAR:
                context_mult *= 1.45
            elif item_type is ItemType.POWER_PELLET:
                context_mult *= 1.35

        inflation = max(0.5, float(auction.inflation_multiplier))
        return base_price * inflation * profile_mult * context_mult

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

        shade = max(0.55, min(1.25, 1.0 / max(0.6, float(auction.inflation_multiplier))))
        surplus = max(0.0, valuation - reserve)
        shaded_surplus = surplus * shade
        scaled_limit = reserve + bid_factor * shaded_surplus

        progress = min(1.0, float(observation.turn) / max(1, self._config.max_turns))
        if progress > 0.70 and auction.item_category is not ItemCategory.SURVIVAL:
            scaled_limit = min(scaled_limit, 0.25 * wallet)

        if auction.auction_type is AuctionType.VICKREY:
            bid_amt = round(min(scaled_limit, wallet), 2)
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
        effective_ceiling = min(valuation, scaled_limit, wallet)
        if current_price <= valuation and current_price <= effective_ceiling and wallet >= max(current_price, bid_amt):
            return Bid(
                agent_id=self._agent_id,
                auction_id=auction.auction_id,
                amount=bid_amt,
                accept_dutch=True,
            )
        return None
