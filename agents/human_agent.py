"""Human-in-the-loop Cyber-Arena agent bridged to HumanInputProtocol."""

from __future__ import annotations

import math

from agents.belief import BayesianBeliefTracker
from core.contracts import (
    AgentAction,
    AgentObservation,
    AuctionType,
    BehaviorProfile,
    BeliefHeatmap,
    Bid,
    DecisionTreeProtocol,
    Direction,
    GameConfig,
    HumanInputProtocol,
    PathPlannerProtocol,
    SearchAlgorithm,
    discretize_features,
)


class HumanControlledAgent:
    """AgentProtocol implementation driven by non-blocking human UI commands."""

    __slots__ = (
        "_agent_id",
        "_profile",
        "_brain",
        "_planner",
        "_human_input",
        "_config",
        "_belief_tracker",
        "_last_belief_heatmap",
        "_last_move",
    )

    def __init__(
        self,
        agent_id: str,
        profile: BehaviorProfile,
        brain: DecisionTreeProtocol,
        planner: PathPlannerProtocol,
        human_input: HumanInputProtocol,
        config: GameConfig | None = None,
    ) -> None:
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        self._agent_id = agent_id
        self._profile = BehaviorProfile(profile)
        self._brain = brain
        self._planner = planner
        self._human_input = human_input
        self._config = config if config is not None else GameConfig()
        self._belief_tracker = BayesianBeliefTracker()
        self._last_belief_heatmap: BeliefHeatmap | None = None
        self._last_move: Direction = Direction.STOP

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def profile(self) -> BehaviorProfile:
        return self._profile

    def get_last_belief_heatmap(self) -> BeliefHeatmap | None:
        """Return the most recently computed observer-scoped Bayesian belief heatmap."""
        return self._last_belief_heatmap

    def decide(self, observation: AgentObservation) -> AgentAction:
        """Poll non-blocking human commands while maintaining live ID3 traces and beliefs."""
        features = discretize_features(observation, self._config)
        trace = self._brain.predict(features)
        self._last_belief_heatmap = self._belief_tracker.update(observation)

        if not observation.self_state.alive:
            return AgentAction(
                move=Direction.STOP,
                bid=None,
                planned_path=(),
                decision_class=trace.predicted_class,
                id3_trace=trace,
                algorithm_used=SearchAlgorithm.NONE.value,
            )

        cmd = self._human_input.poll_command(self._agent_id)
        legal = observation.legal_directions

        if cmd is not None and cmd.move is not None and cmd.move in legal:
            move = cmd.move
            self._last_move = move
        elif self._last_move in legal:
            move = self._last_move
        elif Direction.STOP in legal:
            move = Direction.STOP
        elif legal:
            move = legal[0]
        else:
            move = Direction.STOP

        bid: Bid | None = None
        auction = observation.public_auction
        if (
            auction is not None
            and cmd is not None
            and (cmd.bid_amount is not None or cmd.accept_dutch)
        ):
            target_auction_id = cmd.auction_id or auction.auction_id
            if target_auction_id == auction.auction_id:
                wallet = float(observation.self_state.wallet)
                if auction.auction_type is AuctionType.DUTCH:
                    current_price = float(auction.current_price)
                    if (
                        cmd.accept_dutch
                        and math.isfinite(current_price)
                        and wallet >= current_price
                    ):
                        bid_amt = round(current_price, 2)
                        if wallet >= bid_amt:
                            bid = Bid(
                                agent_id=self._agent_id,
                                auction_id=auction.auction_id,
                                amount=bid_amt,
                                accept_dutch=True,
                            )
                elif auction.auction_type is AuctionType.VICKREY:
                    raw_amt = cmd.bid_amount
                    if (
                        raw_amt is not None
                        and not isinstance(raw_amt, bool)
                        and isinstance(raw_amt, (int, float))
                        and math.isfinite(float(raw_amt))
                    ):
                        f_amt = float(raw_amt)
                        if 0.0 <= f_amt <= wallet:
                            bid_amt = round(f_amt, 2)
                            if 0.0 <= bid_amt <= wallet:
                                bid = Bid(
                                    agent_id=self._agent_id,
                                    auction_id=auction.auction_id,
                                    amount=bid_amt,
                                    accept_dutch=False,
                                )

        pos = observation.self_state.position
        planned_path = (pos, pos.step(move)) if move is not Direction.STOP else (pos,)
        return AgentAction(
            move=move,
            bid=bid,
            planned_path=planned_path,
            decision_class=trace.predicted_class,
            id3_trace=trace,
            algorithm_used=SearchAlgorithm.NONE.value,
        )
