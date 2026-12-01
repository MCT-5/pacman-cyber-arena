"""Composition root connecting engine, market, brain, telemetry, and agents."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from agents import BaselineCyberAgent, BayesianMCTSAgent, HumanControlledAgent
from brain import (
    EvolutionPipeline,
    ID3DecisionTree,
    build_tree_visual_payload,
    generate_synthetic_dataset,
)
from core.contracts import (
    AgentAction,
    AgentMatchStanding,
    AgentObservation,
    AgentProtocol,
    AgentTelemetrySnapshot,
    AuctionOrderBook,
    AuctionType,
    BehaviorProfile,
    BeliefHeatmap,
    DecisionClass,
    DecisionLogRecord,
    DecisionTreeProtocol,
    Direction,
    EventType,
    FeatureVector,
    GameConfig,
    GameEvent,
    HumanInputProtocol,
    ItemType,
    MCTSPlannerProtocol,
    MatchSummary,
    PathPlannerProtocol,
    PublicAuctionSummary,
    ReplayFrame,
    ReplayMetadata,
    StaticMazeLayout,
    TelemetrySinkProtocol,
    TelemetryTick,
    TreeVisualPayload,
    compute_score,
    discretize_features,
    dumps_contract,
)
from engine import DEFAULT_ARENA_LAYOUT, MCTSPlanner, MazeEngine, PathPlanner
from market import Auctioneer
from telemetry import AnalyticsEngine, HeadlessBatchReport, HeadlessRunner

DEFAULT_PROFILE_ORDER: tuple[BehaviorProfile, ...] = (
    BehaviorProfile.PREDATOR,
    BehaviorProfile.SPECULATOR,
    BehaviorProfile.SURVIVOR,
    BehaviorProfile.BALANCED,
)

DEFAULT_V1_CHAMPION_TREE_PATH: Path = (
    Path(__file__).resolve().parent / "agents" / "champion_gen3.json"
)

DEFAULT_V2_CHAMPION_TREE_PATH: Path = (
    Path(__file__).resolve().parent / "agents" / "champion_v2_gen3.json"
)

DEFAULT_CHAMPION_TREE_PATH: Path = (
    DEFAULT_V2_CHAMPION_TREE_PATH
    if DEFAULT_V2_CHAMPION_TREE_PATH.is_file()
    else DEFAULT_V1_CHAMPION_TREE_PATH
)

AgentFactory = Callable[
    [str, BehaviorProfile, DecisionTreeProtocol, PathPlannerProtocol, GameConfig],
    AgentProtocol,
]


def bootstrap_default_trees(
    seed: int = 42,
    generation: int = 0,
) -> dict[BehaviorProfile, ID3DecisionTree]:
    """Train initial pruned ID3 decision trees from synthetic datasets for all 4 profiles."""
    trees: dict[BehaviorProfile, ID3DecisionTree] = {}
    for idx, profile in enumerate(DEFAULT_PROFILE_ORDER):
        samples = generate_synthetic_dataset(
            seed=seed + generation * 97 + idx * 13,
            samples_per_profile=200,
            profile=profile,
        )
        split_idx = max(1, int(len(samples) * 0.8))
        train_samples = samples[:split_idx]
        val_samples = samples[split_idx:]

        tree = ID3DecisionTree(
            tree_id=f"{profile.value.lower()}_gen{generation}",
            generation=generation,
            profile=profile,
        )
        tree.fit(
            train_samples,
            max_depth=5,
            min_samples_split=2,
            min_gain=0.0,
        )
        tree.prune_by_gain(0.01)
        if val_samples:
            tree.post_prune_validation(val_samples)
        trees[profile] = tree
    return trees


def load_trees_from_dir(trees_dir: str | Path) -> dict[BehaviorProfile, ID3DecisionTree]:
    """Load the highest-generation serialized ID3 tree per BehaviorProfile from a directory."""
    base = Path(trees_dir)
    if not base.exists():
        raise FileNotFoundError(f"Trees directory does not exist: {base}")

    search_dirs = [base]
    sub_trees = base / "trees"
    if sub_trees.is_dir():
        search_dirs.append(sub_trees)

    loaded: dict[BehaviorProfile, ID3DecisionTree] = {}
    for directory in search_dirs:
        for json_path in sorted(directory.glob("*.json")):
            tree = ID3DecisionTree.load_json(json_path)
            existing = loaded.get(tree.profile)
            if existing is None or tree.generation >= existing.generation:
                loaded[tree.profile] = tree

    if not loaded:
        raise ValueError(f"No valid ID3 tree JSON files found in {base}")

    defaults = bootstrap_default_trees()
    for profile in DEFAULT_PROFILE_ORDER:
        if profile not in loaded:
            loaded[profile] = defaults[profile]
    return loaded


def load_default_trees(seed: int = 42) -> dict[BehaviorProfile, ID3DecisionTree]:
    """Load `agents/champion_v2_gen3.json` (or v1 fallback) as default tree, or bootstrap gen-0 trees."""
    for candidate_path in (DEFAULT_CHAMPION_TREE_PATH, DEFAULT_V1_CHAMPION_TREE_PATH):
        if candidate_path.is_file():
            champion_tree = ID3DecisionTree.load_json(candidate_path)
            return {profile: champion_tree for profile in DEFAULT_PROFILE_ORDER}
    return bootstrap_default_trees(seed=seed, generation=0)


def load_replay_file(replay_path: str | Path, dashboard: Any) -> ReplayMetadata:
    """Load a JSONL match replay file into a dashboard sink and initialize its layout/config."""
    text = Path(replay_path).read_text(encoding="utf-8")
    meta = dashboard.load_replay_jsonl(text)
    if meta.layout is not None and hasattr(dashboard, "on_match_start"):
        dashboard.on_match_start(
            meta.match_id,
            meta.layout,
            meta.config or GameConfig(),
        )
    return meta


class CyberArena:
    """Orchestrates full matches, headless batches, generational evolution, and tournaments."""

    def __init__(
        self,
        layout: StaticMazeLayout | None = None,
        config: GameConfig | None = None,
        trees: Mapping[BehaviorProfile, DecisionTreeProtocol] | None = None,
        agent_factory: AgentFactory | None = None,
        telemetry_sinks: Sequence[TelemetrySinkProtocol] | None = None,
    ) -> None:
        self._layout: StaticMazeLayout = (
            layout if layout is not None else DEFAULT_ARENA_LAYOUT
        )
        self._config: GameConfig = config if config is not None else GameConfig()
        self._trees: dict[BehaviorProfile, DecisionTreeProtocol] = (
            dict(trees) if trees is not None else dict(load_default_trees())
        )
        self._agent_factory: AgentFactory | None = agent_factory
        self._telemetry_sinks: tuple[TelemetrySinkProtocol, ...] = (
            tuple(telemetry_sinks) if telemetry_sinks is not None else ()
        )

    @property
    def layout(self) -> StaticMazeLayout:
        return self._layout

    @property
    def config(self) -> GameConfig:
        return self._config

    @property
    def trees(self) -> dict[BehaviorProfile, DecisionTreeProtocol]:
        return dict(self._trees)

    def _resolve_sinks(
        self,
        extra_sinks: Sequence[TelemetrySinkProtocol] | None,
    ) -> tuple[TelemetrySinkProtocol, ...]:
        combined: list[TelemetrySinkProtocol] = list(self._telemetry_sinks)
        seen_ids = {id(s) for s in combined}
        if extra_sinks is not None:
            for sink in extra_sinks:
                if id(sink) not in seen_ids:
                    combined.append(sink)
                    seen_ids.add(id(sink))
        return tuple(combined)

    def _create_agents(
        self,
        agent_ids: Sequence[str],
        planner: PathPlannerProtocol,
        active_trees: Mapping[BehaviorProfile, DecisionTreeProtocol],
        active_factory: AgentFactory | None,
        mcts_planner: MCTSPlannerProtocol | None = None,
        human_input: HumanInputProtocol | None = None,
        human_agent_id: str | None = None,
    ) -> tuple[
        dict[str, AgentProtocol],
        dict[str, BehaviorProfile],
        dict[str, DecisionTreeProtocol],
    ]:
        agents: dict[str, AgentProtocol] = {}
        agent_profiles: dict[str, BehaviorProfile] = {}
        agent_trees: dict[str, DecisionTreeProtocol] = {}

        for idx, aid in enumerate(agent_ids):
            profile = DEFAULT_PROFILE_ORDER[idx % len(DEFAULT_PROFILE_ORDER)]
            raw_tree = active_trees[profile]
            tree: DecisionTreeProtocol = (
                ID3DecisionTree.from_dict(raw_tree.to_dict())
                if isinstance(raw_tree, ID3DecisionTree)
                else raw_tree
            )
            if human_input is not None and aid == human_agent_id:
                agent: AgentProtocol = HumanControlledAgent(
                    agent_id=aid,
                    profile=profile,
                    brain=tree,
                    planner=planner,
                    human_input=human_input,
                    config=self._config,
                )
            elif active_factory is not None:
                agent = active_factory(aid, profile, tree, planner, self._config)
            else:
                agent = BaselineCyberAgent(
                    agent_id=aid,
                    profile=profile,
                    brain=tree,
                    planner=planner,
                    config=self._config,
                )
            if (
                mcts_planner is not None
                and hasattr(agent, "set_mcts_planner")
                and getattr(agent, "mcts_planner", None) is None
            ):
                agent.set_mcts_planner(mcts_planner)
            agents[aid] = agent
            agent_profiles[aid] = profile
            agent_trees[aid] = tree
        return agents, agent_profiles, agent_trees

    @staticmethod
    def _safe_decide(agent: AgentProtocol, obs: AgentObservation) -> AgentAction:
        action = agent.decide(obs)
        legal = obs.legal_directions
        if legal:
            if action.move not in legal:
                fallback = (
                    Direction.STOP if Direction.STOP in legal else legal[0]
                )
                action = replace(action, move=fallback)
        elif action.move is not Direction.STOP:
            action = replace(action, move=Direction.STOP)
        return action

    @staticmethod
    def _build_telemetry_tick(
        match_id: str,
        engine: MazeEngine,
        agent_profiles: Mapping[str, BehaviorProfile],
        actions_by_id: Mapping[str, AgentAction],
        order_book: AuctionOrderBook | None,
        events: tuple[GameEvent, ...],
        agents: Mapping[str, AgentProtocol] | None = None,
    ) -> TelemetryTick:
        snapshots: list[AgentTelemetrySnapshot] = []
        for state in engine.get_agent_states():
            aid = state.agent_id
            action = actions_by_id.get(aid)
            score = compute_score(state.wallet, state.turns_survived, state.lives)
            explored_count = len(engine.get_agent_explored_tiles(aid))
            visible_tiles = (
                engine.get_agent_visible_tiles(aid) if state.alive else frozenset()
            )
            agent_obj = agents.get(aid) if agents is not None else None
            belief_heatmap: BeliefHeatmap | None = (
                agent_obj.get_last_belief_heatmap()
                if (agent_obj is not None and hasattr(agent_obj, "get_last_belief_heatmap"))
                else None
            )
            snapshots.append(
                AgentTelemetrySnapshot(
                    agent_id=aid,
                    profile=agent_profiles[aid],
                    position=state.position,
                    alive=state.alive,
                    wallet=state.wallet,
                    lives=state.lives,
                    turns_survived=state.turns_survived,
                    score=score,
                    grace_shield_turns=state.grace_shield_turns,
                    power_pellet_turns=state.power_pellet_turns,
                    sonar_turns=state.sonar_turns,
                    emp_turns=state.emp_turns,
                    move=action.move if action is not None else Direction.STOP,
                    planned_path=action.planned_path if action is not None else (),
                    decision_class=(
                        action.decision_class
                        if action is not None
                        else DecisionClass.EXPLORE_ASTAR
                    ),
                    id3_trace=action.id3_trace if action is not None else None,
                    explored_count=explored_count,
                    visible_tiles=visible_tiles,
                    belief_heatmap=belief_heatmap,
                )
            )

        return TelemetryTick(
            match_id=match_id,
            turn=engine.get_turn(),
            total_money_supply=engine.get_total_money_supply(),
            remaining_coins=engine.get_remaining_coins_count(),
            agents=tuple(snapshots),
            ghosts=engine.get_ghost_snapshots(),
            auction_order_book=order_book,
            events=events,
        )

    @staticmethod
    def _export_tree_topologies(
        agent_trees: Mapping[str, DecisionTreeProtocol],
        actions_by_id: Mapping[str, AgentAction],
        turn: int,
    ) -> dict[str, TreeVisualPayload]:
        payloads: dict[str, TreeVisualPayload] = {}
        for aid, tree in agent_trees.items():
            trace = actions_by_id[aid].id3_trace if aid in actions_by_id else None
            if hasattr(tree, "export_graph_payload"):
                payloads[aid] = tree.export_graph_payload(
                    trace=trace,
                    agent_id=aid,
                    turn=turn,
                )
            elif isinstance(tree, ID3DecisionTree):
                payloads[aid] = build_tree_visual_payload(
                    tree,
                    trace=trace,
                    agent_id=aid,
                    turn=turn,
                )
        return payloads

    def run_match(
        self,
        match_id: str,
        seed: int = 0,
        generation: int = 0,
        collect_decision_logs: bool = False,
        step_delay_fn: Callable[[], None] | None = None,
        *,
        trees: Mapping[BehaviorProfile, DecisionTreeProtocol] | None = None,
        agent_factory: AgentFactory | None = None,
        extra_sinks: Sequence[TelemetrySinkProtocol] | None = None,
        human_input: HumanInputProtocol | None = None,
        human_agent_id: str | None = None,
        replay_output_path: str | Path | None = None,
        mcts_planner: MCTSPlannerProtocol | None = None,
    ) -> tuple[MatchSummary, tuple[DecisionLogRecord, ...]]:
        """Execute a complete 4-agent Cyber-Arena match and return (summary, decision_logs)."""
        start_perf = time.perf_counter()
        cfg = self._config
        agent_ids = tuple(f"pacman_{i}" for i in range(cfg.num_agents))

        resolved_human_id: str | None = None
        if human_input is not None and agent_ids:
            if human_agent_id is None:
                resolved_human_id = agent_ids[0]
            elif human_agent_id == "agent_0" and "agent_0" not in agent_ids:
                resolved_human_id = agent_ids[0]
            else:
                resolved_human_id = human_agent_id

        engine = MazeEngine()
        engine.reset(self._layout, cfg, agent_ids, seed=seed)
        market = Auctioneer(cfg, seed=seed)
        planner = PathPlanner()
        active_mcts = mcts_planner if mcts_planner is not None else MCTSPlanner()

        active_trees = trees if trees is not None else self._trees
        active_factory = agent_factory if agent_factory is not None else self._agent_factory
        agents, agent_profiles, agent_trees = self._create_agents(
            agent_ids,
            planner,
            active_trees,
            active_factory,
            mcts_planner=active_mcts,
            human_input=human_input,
            human_agent_id=resolved_human_id,
        )

        sinks = self._resolve_sinks(extra_sinks)
        tree_sinks = tuple(s for s in sinks if hasattr(s, "set_tree_topologies"))
        live_rebuild_tree_sinks = tuple(
            s for s in tree_sinks if not getattr(s, "updates_trees_on_tick", False)
        )
        if human_input is not None and resolved_human_id is not None and hasattr(human_input, "set_allowed_human_agents"):
            human_input.set_allowed_human_agents((resolved_human_id,))
        for sink in sinks:
            sink.on_match_start(match_id, self._layout, cfg)

        if tree_sinks:
            init_payloads = self._export_tree_topologies(agent_trees, {}, turn=0)
            if init_payloads:
                for sink in tree_sinks:
                    sink.set_tree_topologies(init_payloads)

        replay_frames: list[ReplayFrame] = []
        auctions_won: dict[str, int] = {aid: 0 for aid in agent_ids}
        total_spent: dict[str, float] = {aid: 0.0 for aid in agent_ids}
        last_auction_summary: PublicAuctionSummary | None = None
        seen_auction_ids: set[str] = set()

        score_timeline: dict[str, dict[int, float]] = {aid: {} for aid in agent_ids}
        raw_logs: list[
            tuple[
                int,
                str,
                BehaviorProfile,
                FeatureVector,
                DecisionClass,
                float,
                ItemType | None,
                float,
            ]
        ] = []

        while not engine.is_game_over() and engine.get_turn() < cfg.max_turns:
            turn = engine.get_turn()
            agent_states = engine.get_agent_states()
            low_life_count = sum(
                1
                for s in agent_states
                if s.alive and s.lives <= cfg.low_life_threshold
            )
            total_money_supply = engine.get_total_money_supply()

            public_auction = market.maybe_open_auction(
                turn=turn,
                total_money_supply=total_money_supply,
                low_life_count=low_life_count,
            )
            market_avg_price = market.get_average_market_price()

            auction_events: list[GameEvent] = []
            if (
                public_auction is not None
                and public_auction.auction_id not in seen_auction_ids
            ):
                seen_auction_ids.add(public_auction.auction_id)
                auction_events.append(
                    GameEvent(
                        event_type=EventType.AUCTION_OPENED,
                        turn=turn,
                        message=(
                            f"{public_auction.auction_type.value} auction "
                            f"{public_auction.auction_id} opened for "
                            f"{public_auction.item_type.value}"
                        ),
                        metadata={
                            "auction_id": public_auction.auction_id,
                            "auction_type": public_auction.auction_type.value,
                            "item_type": public_auction.item_type.value,
                            "reserve_price": public_auction.reserve_price,
                        },
                    )
                )

            actions_by_id: dict[str, AgentAction] = {}
            move_actions: dict[str, Direction] = {}
            turn_observations: dict[str, AgentObservation] = {}
            turn_pre_scores: dict[str, float] = {}

            for state in agent_states:
                aid = state.agent_id
                if not state.alive:
                    continue
                obs = engine.build_observation(
                    agent_id=aid,
                    public_auction=public_auction,
                    market_avg_price=market_avg_price,
                    last_auction_summary=last_auction_summary,
                )
                turn_observations[aid] = obs
                pre_score = compute_score(
                    state.wallet, state.turns_survived, state.lives
                )
                turn_pre_scores[aid] = pre_score
                if collect_decision_logs:
                    score_timeline[aid][turn] = pre_score

                action = self._safe_decide(agents[aid], obs)
                actions_by_id[aid] = action
                move_actions[aid] = action.move

                if public_auction is not None and action.bid is not None:
                    bid = action.bid
                    wallet = obs.self_state.wallet
                    dutch_ok = (
                        public_auction.auction_type is not AuctionType.DUTCH
                        or (
                            bid.accept_dutch
                            and bid.amount + 1e-9 >= public_auction.current_price
                            and wallet >= max(public_auction.current_price, bid.amount)
                        )
                    )
                    if (
                        bid.agent_id == aid
                        and bid.auction_id == public_auction.auction_id
                        and not isinstance(bid.amount, bool)
                        and isinstance(bid.amount, (int, float))
                        and math.isfinite(bid.amount)
                        and 0.0 <= bid.amount <= wallet
                        and dutch_ok
                    ):
                        market.submit_bid(bid, wallet)

            living_wallets = (
                engine.get_living_agent_wallets() if public_auction is not None else {}
            )
            order_book, auction_result = market.step_auction(
                turn=turn,
                agent_wallets=living_wallets,
            )

            won_item_this_turn: tuple[str, ItemType, float] | None = None
            if auction_result is not None:
                settled_winner: str | None = None
                settled_price = 0.0
                if auction_result.winner_id is not None:
                    candidate_winner = auction_result.winner_id
                    if engine.debit_wallet(candidate_winner, auction_result.clearing_price):
                        settled_winner = candidate_winner
                        settled_price = auction_result.clearing_price
                        auctions_won[candidate_winner] += 1
                        total_spent[candidate_winner] = round(
                            total_spent[candidate_winner] + settled_price, 6
                        )
                        item_events = engine.apply_auction_item(
                            candidate_winner, auction_result.item_type
                        )
                        auction_events.extend(item_events)
                        won_item_this_turn = (
                            candidate_winner,
                            auction_result.item_type,
                            settled_price,
                        )

                if settled_winner is not None or auction_result.winner_id is None:
                    last_auction_summary = auction_result.to_public_summary()
                else:
                    last_auction_summary = PublicAuctionSummary(
                        auction_id=auction_result.auction_id,
                        auction_type=auction_result.auction_type,
                        item_type=auction_result.item_type,
                        winner_id=None,
                        clearing_price=0.0,
                        resolved_turn=auction_result.resolved_turn,
                    )
                auction_events.append(
                    GameEvent(
                        event_type=EventType.AUCTION_CLEARED,
                        turn=turn,
                        agent_id=settled_winner,
                        message=(
                            f"Auction {auction_result.auction_id} resolved: "
                            f"winner={settled_winner}, "
                            f"price={settled_price}"
                        ),
                        metadata={
                            "auction_id": auction_result.auction_id,
                            "item_type": auction_result.item_type.value,
                            "clearing_price": settled_price,
                        },
                    )
                )

            if cfg.liquidity_tax_rate > 0.0:
                tax_map = market.compute_liquidity_taxes(
                    turn=turn,
                    agent_wallets=engine.get_living_agent_wallets(),
                )
                tax_events = engine.apply_liquidity_tax(tax_map) if tax_map else ()
                turn_tax_collected = round(
                    sum(float(ev.metadata.get("tax_amount", 0.0)) for ev in tax_events),
                    6,
                )
            else:
                tax_events = ()
                turn_tax_collected = 0.0

            step_events = engine.step(move_actions)
            all_events = tuple(auction_events) + tuple(tax_events) + tuple(step_events)

            if collect_decision_logs:
                for aid, obs in turn_observations.items():
                    action = actions_by_id[aid]
                    trace = action.id3_trace
                    features = (
                        trace.features
                        if trace is not None
                        else discretize_features(obs, cfg)
                    )
                    item_type_won: ItemType | None = None
                    price_paid = 0.0
                    if won_item_this_turn is not None and won_item_this_turn[0] == aid:
                        item_type_won = won_item_this_turn[1]
                        price_paid = won_item_this_turn[2]
                    raw_logs.append(
                        (
                            turn,
                            aid,
                            agent_profiles[aid],
                            features,
                            action.decision_class,
                            turn_pre_scores[aid],
                            item_type_won,
                            price_paid,
                        )
                    )

            if live_rebuild_tree_sinks:
                turn_payloads = self._export_tree_topologies(
                    agent_trees,
                    actions_by_id,
                    turn=engine.get_turn(),
                )
                if turn_payloads:
                    for sink in live_rebuild_tree_sinks:
                        sink.set_tree_topologies(turn_payloads)

            if sinks or replay_output_path is not None:
                tick = self._build_telemetry_tick(
                    match_id=match_id,
                    engine=engine,
                    agent_profiles=agent_profiles,
                    actions_by_id=actions_by_id,
                    order_book=order_book,
                    events=all_events,
                    agents=agents,
                )
                for sink in sinks:
                    sink.on_tick(tick)
                if replay_output_path is not None:
                    replay_frames.append(
                        ReplayFrame(
                            match_id=match_id,
                            turn=tick.turn,
                            tick=tick,
                            frame_index=len(replay_frames),
                            remaining_coin_positions=engine.get_remaining_coins(),
                            ghost_pressure_tier=engine.get_ghost_pressure_tier(),
                            liquidity_tax_collected=turn_tax_collected,
                            timestamp_ms=round((time.perf_counter() - start_perf) * 1000.0, 3),
                            is_terminal=engine.is_game_over(),
                        )
                    )

            if step_delay_fn is not None:
                step_delay_fn()

        final_states = engine.get_agent_states()
        last_turn = engine.get_turn()

        final_logs: list[DecisionLogRecord] = []
        if collect_decision_logs:
            for state in final_states:
                score_timeline[state.agent_id][last_turn] = compute_score(
                    state.wallet, state.turns_survived, state.lives
                )
            horizon = max(1, cfg.roi_window_turns)
            for (
                t,
                aid,
                prof,
                features,
                orig_decision,
                pre_score,
                item_type,
                clearing_price,
            ) in raw_logs:
                target_t = min(t + horizon, last_turn)
                timeline = score_timeline[aid]
                post_score = timeline.get(target_t, timeline[last_turn])
                delta = post_score - pre_score
                if item_type is not None and clearing_price > 0.0:
                    realized_roi = round(delta / clearing_price, 6)
                else:
                    realized_roi = round(delta, 6)
                final_logs.append(
                    DecisionLogRecord(
                        match_id=match_id,
                        generation=generation,
                        turn=t,
                        agent_id=aid,
                        profile=prof,
                        features=features,
                        original_decision=orig_decision,
                        adjusted_decision=orig_decision,
                        was_relabeled=False,
                        pre_score=pre_score,
                        post_score=post_score,
                        realized_roi=realized_roi,
                        item_type=item_type,
                        clearing_price=clearing_price,
                    )
                )

        raw_standings: list[AgentMatchStanding] = []
        for state in final_states:
            aid = state.agent_id
            stats = engine.get_agent_stats(aid)
            score = compute_score(state.wallet, state.turns_survived, state.lives)
            raw_standings.append(
                AgentMatchStanding(
                    rank=0,
                    agent_id=aid,
                    profile=agent_profiles[aid],
                    final_wallet=state.wallet,
                    turns_survived=state.turns_survived,
                    remaining_lives=state.lives,
                    final_score=score,
                    coins_collected=stats["coins_collected"],
                    ghosts_eaten=stats["ghosts_eaten"],
                    auctions_won=auctions_won[aid],
                    total_spent=total_spent[aid],
                )
            )

        raw_standings.sort(
            key=lambda s: (
                -s.final_score,
                -s.turns_survived,
                -s.remaining_lives,
                -s.final_wallet,
                s.agent_id,
            )
        )
        standings = tuple(
            replace(s, rank=idx + 1) for idx, s in enumerate(raw_standings)
        )
        winner_id = standings[0].agent_id if standings else ""
        top_quartile_agent_ids = tuple(
            s.agent_id for s in standings[: max(1, math.ceil(len(standings) * 0.25))]
        )
        duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)

        summary = MatchSummary(
            match_id=match_id,
            generation=generation,
            seed=seed,
            layout_name=self._layout.layout_name,
            total_turns=last_turn,
            winner_id=winner_id,
            top_quartile_agent_ids=top_quartile_agent_ids,
            standings=standings,
            auction_history=market.get_history(),
            duration_ms=duration_ms,
        )

        for sink in sinks:
            sink.on_match_end(summary)

        if replay_output_path is not None:
            out_path = Path(replay_output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if replay_frames:
                replay_frames[-1] = replace(replay_frames[-1], is_terminal=True)
            meta = ReplayMetadata(
                match_id=match_id,
                layout=self._layout,
                config=cfg,
                summary=summary,
                total_frames=len(replay_frames),
                schema_version="2.0",
            )
            jsonl_lines = [dumps_contract(meta)]
            jsonl_lines.extend(dumps_contract(frame) for frame in replay_frames)
            jsonl_lines.append(dumps_contract(summary))
            out_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

        return summary, tuple(final_logs)

    def run_headless_batch(
        self,
        num_matches: int,
        base_seed: int = 0,
        generation: int = 0,
        collect_ticks: bool = False,
    ) -> HeadlessBatchReport:
        """Run a sequential batch of matches via `HeadlessRunner`."""

        def _match_fn(seed: int, gen: int, sink: TelemetrySinkProtocol) -> MatchSummary:
            summary, _ = self.run_match(
                match_id=f"headless_g{gen}_s{seed}",
                seed=seed,
                generation=gen,
                collect_decision_logs=False,
                extra_sinks=(sink,) if collect_ticks else (),
            )
            return summary

        runner = HeadlessRunner(_match_fn)
        return runner.run_batch(
            num_matches=num_matches,
            base_seed=base_seed,
            generation=generation,
            collect_ticks=collect_ticks,
        )

    def run_evolution(
        self,
        generations: int = 3,
        matches_per_gen: int = 10,
        base_seed: int = 0,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run multi-generation matches, top-25% ROI evolution, tree exports, and charts."""
        if isinstance(generations, bool) or not isinstance(generations, int) or generations < 1:
            raise ValueError(f"generations must be an integer >= 1, got {generations!r}")
        if isinstance(matches_per_gen, bool) or not isinstance(matches_per_gen, int) or matches_per_gen < 1:
            raise ValueError(
                f"matches_per_gen must be an integer >= 1, got {matches_per_gen!r}"
            )

        pipeline = EvolutionPipeline(seed=base_seed)
        current_trees: dict[BehaviorProfile, DecisionTreeProtocol] = dict(self._trees)
        all_summaries: list[MatchSummary] = []
        all_relabeled_logs: list[DecisionLogRecord] = []
        reports: list[HeadlessBatchReport] = []
        tree_paths: list[Path] = []

        out_root = Path(output_dir) if output_dir is not None else None
        trees_dir = out_root / "trees" if out_root is not None else None

        for gen in range(generations):
            gen_summaries: list[MatchSummary] = []
            gen_logs: list[DecisionLogRecord] = []
            gen_seed = base_seed + gen * matches_per_gen

            def _match_fn(
                seed: int,
                generation_idx: int,
                sink: TelemetrySinkProtocol,
                *,
                active_trees: Mapping[BehaviorProfile, DecisionTreeProtocol] = current_trees,
                summaries_acc: list[MatchSummary] = gen_summaries,
                logs_acc: list[DecisionLogRecord] = gen_logs,
            ) -> MatchSummary:
                summary, logs = self.run_match(
                    match_id=f"evo_g{generation_idx}_s{seed}",
                    seed=seed,
                    generation=generation_idx,
                    collect_decision_logs=True,
                    trees=active_trees,
                    extra_sinks=(sink,),
                )
                summaries_acc.append(summary)
                logs_acc.extend(logs)
                return summary

            runner = HeadlessRunner(_match_fn)
            report = runner.run_batch(
                num_matches=matches_per_gen,
                base_seed=gen_seed,
                generation=gen,
            )
            reports.append(report)
            all_summaries.extend(gen_summaries)

            evolved_trees, relabeled = pipeline.evolve_generation(
                generation=gen + 1,
                summaries=gen_summaries,
                decision_logs=gen_logs,
            )
            current_trees = dict(evolved_trees)
            all_relabeled_logs.extend(relabeled)

            if trees_dir is not None:
                trees_dir.mkdir(parents=True, exist_ok=True)
                for profile, tree in current_trees.items():
                    path = trees_dir / f"{profile.value.lower()}_gen{tree.generation}.json"
                    if isinstance(tree, ID3DecisionTree):
                        tree.save_json(path)
                    else:
                        ID3DecisionTree.from_dict(tree.to_dict()).save_json(path)
                    tree_paths.append(path)

        self._trees = dict(current_trees)

        chart_paths: dict[str, Path] = {}
        if out_root is not None:
            chart_paths = AnalyticsEngine().generate_all_charts(
                all_summaries,
                all_relabeled_logs,
                out_root,
            )

        return {
            "generations": generations,
            "matches_per_gen": matches_per_gen,
            "trees": current_trees,
            "reports": tuple(reports),
            "summaries": tuple(all_summaries),
            "relabeled_logs": tuple(all_relabeled_logs),
            "tree_paths": tuple(tree_paths),
            "chart_paths": chart_paths,
        }

    def run_tournament(
        self,
        num_matches: int = 20,
        base_seed: int = 0,
        trees: Mapping[BehaviorProfile, DecisionTreeProtocol] | None = None,
        agent_factory: AgentFactory | None = None,
    ) -> dict[str, Any]:
        """Run an evaluation tournament and return aggregated scores & profile win rates."""
        if isinstance(num_matches, bool) or not isinstance(num_matches, int) or num_matches < 1:
            raise ValueError(f"num_matches must be an integer >= 1, got {num_matches!r}")

        active_trees = trees if trees is not None else self._trees
        active_factory = agent_factory if agent_factory is not None else self._agent_factory

        summaries: list[MatchSummary] = []

        def _match_fn(seed: int, gen: int, sink: TelemetrySinkProtocol) -> MatchSummary:
            summary, _ = self.run_match(
                match_id=f"tournament_s{seed}",
                seed=seed,
                generation=gen,
                collect_decision_logs=False,
                trees=active_trees,
                agent_factory=active_factory,
                extra_sinks=(sink,),
            )
            summaries.append(summary)
            return summary

        runner = HeadlessRunner(_match_fn)
        report = runner.run_batch(
            num_matches=num_matches,
            base_seed=base_seed,
            generation=0,
        )

        score_lists: dict[BehaviorProfile, list[float]] = {p: [] for p in DEFAULT_PROFILE_ORDER}
        wallet_lists: dict[BehaviorProfile, list[float]] = {p: [] for p in DEFAULT_PROFILE_ORDER}
        turns_lists: dict[BehaviorProfile, list[int]] = {p: [] for p in DEFAULT_PROFILE_ORDER}
        coins_lists: dict[BehaviorProfile, list[int]] = {p: [] for p in DEFAULT_PROFILE_ORDER}
        ghosts_lists: dict[BehaviorProfile, list[int]] = {p: [] for p in DEFAULT_PROFILE_ORDER}

        for summary in summaries:
            for standing in summary.standings:
                prof = standing.profile
                score_lists.setdefault(prof, []).append(standing.final_score)
                wallet_lists.setdefault(prof, []).append(standing.final_wallet)
                turns_lists.setdefault(prof, []).append(standing.turns_survived)
                coins_lists.setdefault(prof, []).append(standing.coins_collected)
                ghosts_lists.setdefault(prof, []).append(standing.ghosts_eaten)

        win_counts = {
            p.value: report.win_counts_by_profile.get(p, 0) for p in DEFAULT_PROFILE_ORDER
        }
        win_rates = {
            p.value: round(win_counts[p.value] / num_matches, 6)
            for p in DEFAULT_PROFILE_ORDER
        }
        mean_scores = {
            p.value: (
                round(sum(score_lists[p]) / len(score_lists[p]), 4)
                if score_lists[p]
                else 0.0
            )
            for p in DEFAULT_PROFILE_ORDER
        }
        profile_stats = {
            p.value: {
                "wins": win_counts[p.value],
                "win_rate": win_rates[p.value],
                "mean_score": mean_scores[p.value],
                "mean_wallet": (
                    round(sum(wallet_lists[p]) / len(wallet_lists[p]), 4)
                    if wallet_lists[p]
                    else 0.0
                ),
                "mean_turns_survived": (
                    round(sum(turns_lists[p]) / len(turns_lists[p]), 4)
                    if turns_lists[p]
                    else 0.0
                ),
                "mean_coins_collected": (
                    round(sum(coins_lists[p]) / len(coins_lists[p]), 4)
                    if coins_lists[p]
                    else 0.0
                ),
                "mean_ghosts_eaten": (
                    round(sum(ghosts_lists[p]) / len(ghosts_lists[p]), 4)
                    if ghosts_lists[p]
                    else 0.0
                ),
            }
            for p in DEFAULT_PROFILE_ORDER
        }

        return {
            "num_matches": num_matches,
            "base_seed": base_seed,
            "elapsed_seconds": report.elapsed_seconds,
            "matches_per_sec": report.matches_per_sec,
            "mean_winner_score": report.mean_winner_score,
            "win_counts": win_counts,
            "win_rates": win_rates,
            "mean_scores": mean_scores,
            "profile_stats": profile_stats,
            "summaries": tuple(summaries),
        }
