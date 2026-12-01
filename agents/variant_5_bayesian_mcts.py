"""Variant 5: Bayesian spatial belief tracking + UCB1 MCTS + opponent auction shading."""

from __future__ import annotations

import math

from agents.auction_modeler import OpponentAuctionModeler
from agents.baseline_agent import BaselineCyberAgent
from agents.belief import BayesianBeliefTracker
from core.contracts import (
    AgentAction,
    AgentObservation,
    AuctionType,
    BehaviorProfile,
    BeliefHeatmap,
    Bid,
    DecisionClass,
    DecisionTreeProtocol,
    Direction,
    FeatureVector,
    GameConfig,
    ItemType,
    MCTSPlannerProtocol,
    PathPlannerProtocol,
    Position,
    PublicAuctionState,
    SearchAlgorithm,
)


class BayesianMCTSAgent(BaselineCyberAgent):
    """v2.0 champion agent combining Bayesian FoV belief tracking, conservative UCB1 MCTS, and liquidity-shaded bidding."""

    __slots__ = (
        "_mcts_planner",
        "_belief_tracker",
        "_auction_modeler",
        "_last_belief_heatmap",
        "_ucb_c",
        "_rollout_depth",
        "_simulations",
    )

    def __init__(
        self,
        agent_id: str,
        profile: BehaviorProfile,
        brain: DecisionTreeProtocol,
        planner: PathPlannerProtocol,
        config: GameConfig | None = None,
        mcts_planner: MCTSPlannerProtocol | None = None,
        *,
        ucb_c: float = 0.90,
        rollout_depth: int = 7,
        simulations: int | None = None,
    ) -> None:
        super().__init__(
            agent_id,
            profile,
            brain,
            planner,
            config=config,
            minimax_depth=3,
            aggressive_bid_factor=0.72,
            conservative_bid_factor=0.38,
        )
        self._mcts_planner: MCTSPlannerProtocol | None = mcts_planner
        self._belief_tracker = BayesianBeliefTracker()
        self._auction_modeler = OpponentAuctionModeler(self._config)
        self._last_belief_heatmap: BeliefHeatmap | None = None
        self._ucb_c = float(ucb_c)
        self._rollout_depth = int(rollout_depth)
        self._simulations = (
            int(simulations) if simulations is not None else int(self._config.mcts_simulations)
        )

    @property
    def mcts_planner(self) -> MCTSPlannerProtocol | None:
        return self._mcts_planner

    def set_mcts_planner(self, mcts_planner: MCTSPlannerProtocol | None) -> None:
        """Attach or replace the MCTSPlannerProtocol instance."""
        self._mcts_planner = mcts_planner

    def get_last_belief_heatmap(self) -> BeliefHeatmap | None:
        """Return the most recently updated observer-scoped BeliefHeatmap."""
        return self._last_belief_heatmap

    def decide(self, observation: AgentObservation) -> AgentAction:
        """Update Bayesian spatial beliefs and opponent auction model before deciding."""
        self._last_belief_heatmap = self._belief_tracker.update(observation)
        self._auction_modeler.observe(observation)
        return super().decide(observation)

    def _plan_move(
        self,
        observation: AgentObservation,
        decision_class: DecisionClass,
    ) -> tuple[Direction, tuple[Position, ...], str]:
        self_pos = observation.self_state.position
        visible_ghosts = observation.visible_ghosts
        ghost_probs = self._belief_tracker.get_ghost_probabilities()
        rival_probs = self._belief_tracker.get_rival_probabilities()
        local_danger = self._belief_tracker.local_ghost_danger(self_pos, radius=3)

        use_mcts = self._mcts_planner is not None and (
            bool(visible_ghosts)
            or local_danger >= 0.10
            or decision_class in (DecisionClass.FLEE_MINIMAX, DecisionClass.HUNT_POWER)
        )

        if use_mcts and self._mcts_planner is not None:
            move, planned_path = self._mcts_planner.mcts_move(
                observation,
                simulations=self._simulations,
                rollout_depth=self._rollout_depth,
                ucb_c=self._ucb_c,
                belief_ghost_probs=ghost_probs,
            )
            algorithm_used = SearchAlgorithm.MCTS.value
        elif visible_ghosts:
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
                layout = observation.static_layout
                danger_weight = 4.0 if observation.self_state.power_pellet_turns > 0 else 30.0

                def _coin_cost(pos: Position) -> tuple[float, int, int, int]:
                    dist = self_pos.manhattan_distance(pos)
                    g_risk = ghost_probs.get(pos, 0.0)
                    for _, nbr in layout.walkable_neighbors(pos):
                        g_risk += 0.35 * ghost_probs.get(nbr, 0.0)
                    r_risk = rival_probs.get(pos, 0.0)
                    cost = float(dist) + danger_weight * g_risk + 14.0 * r_risk
                    return (round(cost, 6), dist, pos.row, pos.col)

                target = min(coin_pool, key=_coin_cost)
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
        valuation = super()._compute_item_valuation(auction, observation, features)
        item_type = auction.item_type

        entropy = (
            self._last_belief_heatmap.entropy
            if self._last_belief_heatmap is not None
            else 0.0
        )
        if item_type is ItemType.SONAR_RADAR and entropy >= 2.5:
            valuation *= min(1.45, 1.0 + 0.06 * entropy)

        local_danger = self._belief_tracker.local_ghost_danger(
            observation.self_state.position, radius=3
        )
        if item_type in (ItemType.POWER_PELLET, ItemType.GHOST_BRIBE) and local_danger >= 0.12:
            valuation *= 1.0 + min(0.45, local_danger)

        wallet = float(observation.self_state.wallet)
        threshold = float(self._config.liquidity_tax_threshold)
        if self._config.liquidity_tax_rate > 0.0 and wallet > threshold:
            excess_ratio = (wallet - threshold) / max(1.0, threshold)
            valuation *= 1.0 + min(0.35, 0.20 * excess_ratio)

        return valuation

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

        if not math.isfinite(valuation) or valuation < reserve or wallet < reserve:
            return None

        lives = observation.self_state.lives
        item_type = auction.item_type
        wallet_cap = (
            0.85 * wallet
            if (item_type is ItemType.EXTRA_LIFE and lives <= 1)
            else 0.55 * wallet
        )

        shade = self._auction_modeler.compute_bid_shade_factor(
            auction, wallet, valuation
        )
        shade = min(1.0, shade * 0.92)
        if (
            self._config.liquidity_tax_rate > 0.0
            and wallet > float(self._config.liquidity_tax_threshold)
        ):
            shade = min(1.08, shade * 1.08)

        shaded_valuation = max(reserve, valuation * shade)
        surplus = max(0.0, shaded_valuation - reserve)
        scaled_limit = min(wallet_cap, reserve + bid_factor * surplus)

        if auction.auction_type is AuctionType.VICKREY:
            bid_amt = min(wallet, round(scaled_limit, 2))
            if reserve <= bid_amt <= wallet:
                return Bid(
                    agent_id=self._agent_id,
                    auction_id=auction.auction_id,
                    amount=bid_amt,
                    accept_dutch=False,
                )
            return None

        current_price = float(auction.current_price)
        dutch_ceiling = (
            min(wallet, shaded_valuation)
            if (item_type is ItemType.EXTRA_LIFE and lives <= 1)
            else min(wallet_cap, 1.25 * reserve)
        )
        effective_ceiling = min(shaded_valuation, scaled_limit, dutch_ceiling)
        bid_amt = round(current_price, 2)
        if (
            current_price <= effective_ceiling
            and wallet >= max(current_price, bid_amt)
        ):
            return Bid(
                agent_id=self._agent_id,
                auction_id=auction.auction_id,
                amount=bid_amt,
                accept_dutch=True,
            )
        return None
