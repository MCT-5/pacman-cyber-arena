"""EconomicSpeculatorAgent variant for Pacman-Cyber-Arena."""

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
    FogUncertaintyBucket,
    GameConfig,
    ITEM_CATALOG,
    ItemCategory,
    ItemType,
    PathPlannerProtocol,
    Position,
    PublicAuctionState,
    SearchAlgorithm,
    discretize_features,
)


class EconomicSpeculatorAgent(BaselineCyberAgent):
    """Speculator agent enforcing strict capital preservation, auction sniping, and risk-aware coin collection."""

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
            aggressive_bid_factor=0.45,
            conservative_bid_factor=0.20,
        )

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
                context_mult *= 1.80
            elif lives <= 2:
                context_mult *= 1.25
        if item_type is ItemType.POWER_PELLET and observation.visible_ghosts:
            context_mult *= 1.20
        if item_type is ItemType.SONAR_RADAR and features.fog_uncertainty is FogUncertaintyBucket.HIGH:
            context_mult *= 1.25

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

        # Enforce spend cap
        is_extra_life = auction.item_type is ItemType.EXTRA_LIFE
        lives = observation.self_state.lives
        if is_extra_life and lives <= 1:
            cap = 0.85 * wallet
        else:
            is_survival = ITEM_CATALOG[auction.item_type].category is ItemCategory.SURVIVAL
            cap = 0.50 * wallet if is_survival else 0.35 * wallet

        surplus = max(0.0, valuation - reserve)
        scaled_limit = reserve + bid_factor * surplus

        if auction.auction_type is AuctionType.VICKREY:
            raw_bid = min(cap, scaled_limit)
            bid_amt = round(raw_bid, 2)
            if reserve <= bid_amt <= wallet and bid_amt <= cap:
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
        effective_ceiling = min(valuation, scaled_limit, cap)
        if (
            current_price <= reserve * 1.15
            and current_price <= effective_ceiling
            and current_price <= valuation
            and wallet >= max(current_price, bid_amt)
        ):
            return Bid(
                agent_id=self._agent_id,
                auction_id=auction.auction_id,
                amount=bid_amt,
                accept_dutch=True,
            )
        return None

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

            non_frightened_ghosts = [g for g in visible_ghosts if not g.frightened]

            if coin_pool:
                def coin_cost(coin: Position) -> tuple[float, int, int]:
                    dist = self_pos.manhattan_distance(coin)
                    risk_penalty = 0
                    for g in non_frightened_ghosts:
                        if g.position.manhattan_distance(coin) <= 2:
                            risk_penalty = 8
                            break
                    total_cost = float(dist + risk_penalty)
                    return (total_cost, coin.row, coin.col)

                best_coin = min(coin_pool, key=coin_cost)
                move, planned_path = self._planner.astar_path(observation, best_coin)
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
