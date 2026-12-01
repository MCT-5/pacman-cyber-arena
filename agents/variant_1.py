"""Aggressive Predator Agent (Variant 1) for Pacman Cyber-Arena."""

from __future__ import annotations

import math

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
    ItemType,
    PathPlannerProtocol,
    Position,
    PublicAuctionState,
    SearchAlgorithm,
)
from agents.baseline_agent import BaselineCyberAgent


class AggressivePredatorAgent(BaselineCyberAgent):
    """Aggressive Predator Agent prioritizing active ghost hunting, power pellets, ghost bribes, and deep minimax."""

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
            minimax_depth=4,
            aggressive_bid_factor=0.90,
            conservative_bid_factor=0.55,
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

        has_power = observation.self_state.power_pellet_turns > 0
        ghost_threshold = 4 if has_power else 3

        use_minimax = (
            min_ghost_dist is not None and min_ghost_dist <= ghost_threshold
        ) or (
            decision_class in (DecisionClass.FLEE_MINIMAX, DecisionClass.HUNT_POWER)
            and bool(visible_ghosts)
        )

        if use_minimax:
            move, planned_path = self._planner.minimax_move(observation, depth=4)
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
        profile_mult = 1.75 if item_type is ItemType.POWER_PELLET else (
            1.55 if item_type is ItemType.GHOST_BRIBE else (
                1.50 if item_type is ItemType.EMP_SABOTAGE else (
                    1.30 if item_type is ItemType.EXTRA_LIFE else 1.15
                )
            )
        )

        context_mult = 1.0
        lives = observation.self_state.lives
        if item_type is ItemType.POWER_PELLET:
            context_mult *= 1.30
        elif item_type is ItemType.GHOST_BRIBE:
            context_mult *= 1.25
        elif item_type is ItemType.EXTRA_LIFE:
            if lives <= 1:
                context_mult *= 1.50
            elif lives <= 2:
                context_mult *= 1.15
        elif item_type is ItemType.SONAR_RADAR and features.fog_uncertainty is FogUncertaintyBucket.HIGH:
            context_mult *= 1.30
        elif item_type is ItemType.EMP_SABOTAGE and observation.visible_agents:
            context_mult *= 1.15

        if observation.visible_ghosts:
            if item_type is ItemType.POWER_PELLET:
                context_mult *= 1.30
            elif item_type is ItemType.GHOST_BRIBE:
                context_mult *= 1.25

        inflation = max(0.5, float(auction.inflation_multiplier))
        return base_price * inflation * profile_mult * context_mult

    def _resolve_bid_factor(
        self,
        auction: PublicAuctionState,
        observation: AgentObservation,
        decision_class: DecisionClass,
    ) -> float | None:
        wallet = float(observation.self_state.wallet)
        reserve = float(auction.reserve_price)
        if wallet >= reserve + 10.0:
            if bool(observation.visible_ghosts) or decision_class in (
                DecisionClass.AGGRESSIVE_BID,
                DecisionClass.HUNT_POWER,
                DecisionClass.FLEE_MINIMAX,
            ):
                return self._aggressive_bid_factor

        if decision_class is DecisionClass.AGGRESSIVE_BID:
            return self._aggressive_bid_factor
        if decision_class is DecisionClass.CONSERVATIVE_BID:
            return self._conservative_bid_factor

        item_type = auction.item_type
        is_high_priority_survival = (
            item_type is ItemType.EXTRA_LIFE
            and observation.self_state.lives <= 2
        )
        is_high_priority_power = item_type is ItemType.POWER_PELLET and (
            decision_class is DecisionClass.HUNT_POWER
            or bool(observation.visible_ghosts)
        )
        is_high_priority_bribe = (
            item_type is ItemType.GHOST_BRIBE
            and (decision_class is DecisionClass.FLEE_MINIMAX or bool(observation.visible_ghosts))
        )

        if is_high_priority_survival or is_high_priority_power or is_high_priority_bribe:
            return self._aggressive_bid_factor if wallet >= reserve + 10.0 else self._conservative_bid_factor
        return None
