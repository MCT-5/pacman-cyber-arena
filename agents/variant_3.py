"""InfoSabotageTacticianAgent variant for Pacman-Cyber-Arena."""

from __future__ import annotations

import math

from agents.baseline_agent import BaselineCyberAgent, _PROFILE_ITEM_WEIGHTS
from core.contracts import (
    AgentObservation,
    AuctionType,
    BehaviorProfile,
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


class InfoSabotageTacticianAgent(BaselineCyberAgent):
    """Tactician agent prioritizing SONAR_RADAR and EMP_SABOTAGE with cluster-based coin navigation."""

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
            aggressive_bid_factor=0.78,
            conservative_bid_factor=0.42,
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
        self_pos = observation.self_state.position

        if item_type is ItemType.EXTRA_LIFE:
            if lives <= self._config.low_life_threshold:
                context_mult *= 2.10
            elif lives <= 2:
                context_mult *= 1.30

        if item_type is ItemType.SONAR_RADAR:
            context_mult *= 2.20
            if features.fog_uncertainty is FogUncertaintyBucket.HIGH:
                context_mult *= 1.35

        if item_type is ItemType.EMP_SABOTAGE:
            context_mult *= 2.10
            emp_radius = float(self._config.emp_sabotage_radius)
            any_rival_in_range = any(
                self_pos.manhattan_distance(agent.position) <= emp_radius
                for agent in observation.visible_agents
            )
            if any_rival_in_range:
                context_mult *= 1.35

        if item_type is ItemType.POWER_PELLET and observation.visible_ghosts:
            context_mult *= 1.25
        if item_type is ItemType.GHOST_BRIBE and observation.visible_ghosts:
            context_mult *= 1.20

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
        self_pos = observation.self_state.position
        avg_price = max(1.0, float(observation.market_avg_price))
        is_rich = observation.self_state.wallet >= 1.5 * avg_price

        total_walkable = max(1, observation.static_layout.total_walkable_tiles)
        high_fog = (not observation.sonar_active) and (
            (len(observation.explored_tiles) / total_walkable) < 0.5
        )
        is_sonar_high_fog = item_type is ItemType.SONAR_RADAR and high_fog
        emp_radius = float(self._config.emp_sabotage_radius)
        any_rival_in_range = (
            item_type is ItemType.EMP_SABOTAGE
            and any(self_pos.manhattan_distance(agent.position) <= emp_radius for agent in observation.visible_agents)
        )

        if is_sonar_high_fog or any_rival_in_range:
            return self._aggressive_bid_factor if is_rich else self._conservative_bid_factor

        is_high_priority_survival = (
            item_type is ItemType.EXTRA_LIFE
            and observation.self_state.lives <= self._config.low_life_threshold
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

            if observation.sonar_active and observation.visible_coins:
                best_coin: Position | None = None
                best_score = -math.inf
                for coin in observation.visible_coins:
                    cluster_count = sum(
                        1
                        for other in observation.visible_coins
                        if other != coin and coin.manhattan_distance(other) <= 3
                    )
                    dist = float(self_pos.manhattan_distance(coin))
                    score = float(cluster_count) - 0.5 * dist
                    if score > best_score:
                        best_score = score
                        best_coin = coin

                if best_coin is not None:
                    move, planned_path = self._planner.astar_path(observation, best_coin)
                    algorithm_used = SearchAlgorithm.ASTAR.value
            elif coin_pool:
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
