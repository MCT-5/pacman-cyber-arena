"""CLI entry point for Pacman Market Survival: Cyber-Arena."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from agents import BayesianMCTSAgent
from arena import AgentFactory, CyberArena, load_replay_file, load_trees_from_dir
from core.contracts import GameConfig
from telemetry import AnalyticsEngine, DashboardServer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cyber-arena",
        description="Pacman Market Survival: Cyber-Arena CLI",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--headless",
        action="store_true",
        help="Run a high-speed headless batch simulation (default mode).",
    )
    mode_group.add_argument(
        "--visual",
        action="store_true",
        help="Run a live match streamed to the Flask + SSE Canvas dashboard.",
    )
    mode_group.add_argument(
        "--evolve",
        action="store_true",
        help="Run multi-generation ID3 ROI evolution and optional chart export.",
    )
    mode_group.add_argument(
        "--tournament",
        action="store_true",
        help="Run an evaluation tournament across profiles and report win rates.",
    )
    mode_group.add_argument(
        "--replay",
        type=str,
        default=None,
        help="Load a JSONL match replay file for validation or dashboard playback.",
    )

    # v2.0 interactive, rebalancing, replay, and agent policy flags
    parser.add_argument(
        "--human",
        action="store_true",
        help="Enable human-in-the-loop control of pacman_0 via the dashboard Human Controls / API.",
    )
    parser.add_argument(
        "--meta-balance",
        action="store_true",
        help="Enable v2.0 economic rebalancing (progressive idle-liquidity tax + late-game ghost pressure).",
    )
    parser.add_argument(
        "--record-replay",
        type=str,
        default=None,
        help="Optional JSONL output path to record match frames for replay scrubbing.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="When used with --replay, start and hold the Flask replay dashboard server until interrupted.",
    )
    parser.add_argument(
        "--agent-variant",
        choices=("baseline", "variant_5"),
        default="baseline",
        help="Agent policy to use in matches (default: baseline).",
    )

    # Common & headless / tournament flags
    parser.add_argument(
        "--matches",
        type=int,
        default=10,
        help="Number of matches for --headless or --tournament (default: 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base deterministic PRNG seed (default: 42).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=300,
        help="Maximum turns per match (default: 300).",
    )
    parser.add_argument(
        "--charts-dir",
        type=str,
        default=None,
        help="Optional directory to output PNG analytics charts in --headless mode.",
    )

    # Visual mode flags
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host for --visual dashboard server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Bind port for --visual dashboard server (default: 5000).",
    )
    parser.add_argument(
        "--tick-delay",
        type=float,
        default=0.15,
        help="Base delay in seconds per tick in --visual mode (default: 0.15).",
    )

    # Evolution mode flags
    parser.add_argument(
        "--generations",
        type=int,
        default=3,
        help="Number of generations in --evolve mode (default: 3).",
    )
    parser.add_argument(
        "--matches-per-gen",
        type=int,
        default=10,
        help="Matches per generation in --evolve mode (default: 10).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save evolved ID3 JSON trees and PNG charts in --evolve mode.",
    )

    # Tournament mode flags
    parser.add_argument(
        "--trees-dir",
        type=str,
        default=None,
        help="Directory containing serialized ID3 tree JSON files for --tournament.",
    )
    return parser


def _build_agent_factory(variant: str) -> AgentFactory | None:
    if variant == "variant_5":
        return lambda aid, prof, tree, planner, cfg: BayesianMCTSAgent(
            aid, prof, tree, planner, cfg
        )
    return None


def _run_headless(
    args: argparse.Namespace,
    config: GameConfig,
    agent_factory: AgentFactory | None = None,
) -> int:
    arena = CyberArena(config=config, agent_factory=agent_factory)
    if args.charts_dir is not None or args.record_replay is not None:
        summaries = []
        logs = []
        collect_logs = args.charts_dir is not None
        for idx in range(args.matches):
            seed = args.seed + idx
            replay_path = (
                args.record_replay
                if (args.record_replay is not None and idx == args.matches - 1)
                else None
            )
            summary, match_logs = arena.run_match(
                match_id=f"headless_s{seed}",
                seed=seed,
                generation=0,
                collect_decision_logs=collect_logs,
                replay_output_path=replay_path,
            )
            summaries.append(summary)
            logs.extend(match_logs)

        if args.charts_dir is not None:
            chart_paths = AnalyticsEngine().generate_all_charts(
                summaries, logs, args.charts_dir
            )
            print(
                f"[HEADLESS] Completed {len(summaries)} matches; "
                f"charts saved to {', '.join(str(p) for p in chart_paths.values())}"
            )
        else:
            print(
                f"[HEADLESS] Completed {len(summaries)} matches; "
                f"replay saved to {args.record_replay}"
            )
        return 0

    report = arena.run_headless_batch(
        num_matches=args.matches,
        base_seed=args.seed,
        generation=0,
    )
    win_str = ", ".join(
        f"{p.value}={count}" for p, count in report.win_counts_by_profile.items()
    )
    print(
        f"[HEADLESS] matches={report.total_matches} "
        f"elapsed={report.elapsed_seconds:.3f}s "
        f"throughput={report.matches_per_sec:.2f} matches/s "
        f"mean_winner_score={report.mean_winner_score:.2f} "
        f"wins=({win_str})"
    )
    return 0


def _run_visual(
    args: argparse.Namespace,
    config: GameConfig,
    agent_factory: AgentFactory | None = None,
) -> int:
    dashboard = DashboardServer()
    dashboard.start_background(host=args.host, port=args.port)
    mode_tag = "HUMAN" if args.human else "VISUAL"
    print(f"[{mode_tag}] Dashboard live at http://{args.host}:{args.port}/")

    arena = CyberArena(
        config=config,
        agent_factory=agent_factory,
        telemetry_sinks=(dashboard,),
    )
    base_delay = max(0.0, float(args.tick_delay))

    def _step_delay() -> None:
        while dashboard.is_paused:
            time.sleep(0.05)
        delay = base_delay / max(0.1, dashboard.playback_speed)
        if delay > 0.0:
            time.sleep(delay)

    summary, _ = arena.run_match(
        match_id=f"{mode_tag.lower()}_s{args.seed}",
        seed=args.seed,
        generation=0,
        collect_decision_logs=False,
        step_delay_fn=_step_delay,
        human_input=dashboard if args.human else None,
        human_agent_id="pacman_0" if args.human else None,
        replay_output_path=args.record_replay,
    )
    print(
        f"[{mode_tag}] Match {summary.match_id} finished in {summary.total_turns} turns; "
        f"winner={summary.winner_id}"
    )
    return 0


def _run_evolve(
    args: argparse.Namespace,
    config: GameConfig,
    agent_factory: AgentFactory | None = None,
) -> int:
    arena = CyberArena(config=config, agent_factory=agent_factory)
    result = arena.run_evolution(
        generations=args.generations,
        matches_per_gen=args.matches_per_gen,
        base_seed=args.seed,
        output_dir=args.output_dir,
    )
    print(
        f"[EVOLVE] Completed {result['generations']} generations x "
        f"{result['matches_per_gen']} matches "
        f"({len(result['summaries'])} total matches, "
        f"{len(result['relabeled_logs'])} elite ROI logs)."
    )
    if args.output_dir is not None:
        print(
            f"[EVOLVE] Saved {len(result['tree_paths'])} trees and "
            f"{len(result['chart_paths'])} charts in {args.output_dir}"
        )
    return 0


def _run_tournament(
    args: argparse.Namespace,
    config: GameConfig,
    agent_factory: AgentFactory | None = None,
) -> int:
    trees = load_trees_from_dir(args.trees_dir) if args.trees_dir is not None else None
    arena = CyberArena(config=config, trees=trees, agent_factory=agent_factory)
    result = arena.run_tournament(
        num_matches=args.matches,
        base_seed=args.seed,
        trees=trees,
        agent_factory=agent_factory,
    )
    print(
        f"[TOURNAMENT] matches={result['num_matches']} "
        f"mean_winner_score={result['mean_winner_score']:.2f} "
        f"win_rates={result['win_rates']} "
        f"mean_scores={result['mean_scores']}"
    )
    return 0


def _run_replay(args: argparse.Namespace) -> int:
    replay_path = Path(args.replay)
    if not replay_path.is_file():
        print(f"[REPLAY ERROR] Replay file not found: {replay_path}", file=sys.stderr)
        return 2
    dashboard = DashboardServer()
    try:
        meta = load_replay_file(replay_path, dashboard)
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
        print(f"[REPLAY ERROR] Failed to load replay {replay_path}: {exc}", file=sys.stderr)
        return 2
    winner = meta.summary.winner_id if meta.summary is not None else "N/A"
    print(
        f"[REPLAY] match_id={meta.match_id} frames={meta.total_frames} "
        f"schema={meta.schema_version} winner={winner}"
    )
    if args.serve:
        dashboard.start_background(host=args.host, port=args.port)
        print(
            f"[REPLAY] Replay dashboard live at http://{args.host}:{args.port}/ "
            "(Ctrl+C to stop)"
        )
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.max_turns < 1:
        parser.error("--max-turns must be >= 1")
    if args.matches < 0:
        parser.error("--matches must be >= 0")

    if args.replay is not None:
        return _run_replay(args)

    if args.meta_balance:
        config = GameConfig(
            max_turns=args.max_turns,
            liquidity_tax_threshold=40.0,
            liquidity_tax_rate=0.12,
            liquidity_tax_max_rate=0.35,
            liquidity_tax_interval=5,
            ghost_pressure_start_turn=90,
            ghost_pressure_interval=8,
        )
    else:
        config = GameConfig(max_turns=args.max_turns)

    agent_factory = _build_agent_factory(args.agent_variant)

    if args.visual or args.human:
        return _run_visual(args, config, agent_factory=agent_factory)
    if args.evolve:
        return _run_evolve(args, config, agent_factory=agent_factory)
    if args.tournament:
        return _run_tournament(args, config, agent_factory=agent_factory)
    return _run_headless(args, config, agent_factory=agent_factory)


if __name__ == "__main__":
    raise SystemExit(main())
