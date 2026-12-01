"""CLI entry point for Pacman Market Survival: Cyber-Arena."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence

from arena import CyberArena, load_trees_from_dir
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


def _run_headless(args: argparse.Namespace, config: GameConfig) -> int:
    arena = CyberArena(config=config)
    if args.charts_dir is not None:
        summaries = []
        logs = []
        for idx in range(args.matches):
            seed = args.seed + idx
            summary, match_logs = arena.run_match(
                match_id=f"headless_s{seed}",
                seed=seed,
                generation=0,
                collect_decision_logs=True,
            )
            summaries.append(summary)
            logs.extend(match_logs)
        chart_paths = AnalyticsEngine().generate_all_charts(
            summaries, logs, args.charts_dir
        )
        print(
            f"[HEADLESS] Completed {len(summaries)} matches; "
            f"charts saved to {', '.join(str(p) for p in chart_paths.values())}"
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


def _run_visual(args: argparse.Namespace, config: GameConfig) -> int:
    dashboard = DashboardServer()
    dashboard.start_background(host=args.host, port=args.port)
    print(f"[VISUAL] Dashboard live at http://{args.host}:{args.port}/")

    arena = CyberArena(config=config, telemetry_sinks=(dashboard,))
    base_delay = max(0.0, float(args.tick_delay))

    def _step_delay() -> None:
        while dashboard.is_paused:
            time.sleep(0.05)
        delay = base_delay / max(0.1, dashboard.playback_speed)
        if delay > 0.0:
            time.sleep(delay)

    summary, _ = arena.run_match(
        match_id=f"visual_s{args.seed}",
        seed=args.seed,
        generation=0,
        collect_decision_logs=False,
        step_delay_fn=_step_delay,
    )
    print(
        f"[VISUAL] Match {summary.match_id} finished in {summary.total_turns} turns; "
        f"winner={summary.winner_id}"
    )
    return 0


def _run_evolve(args: argparse.Namespace, config: GameConfig) -> int:
    arena = CyberArena(config=config)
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


def _run_tournament(args: argparse.Namespace, config: GameConfig) -> int:
    trees = load_trees_from_dir(args.trees_dir) if args.trees_dir is not None else None
    arena = CyberArena(config=config, trees=trees)
    result = arena.run_tournament(
        num_matches=args.matches,
        base_seed=args.seed,
        trees=trees,
    )
    print(
        f"[TOURNAMENT] matches={result['num_matches']} "
        f"mean_winner_score={result['mean_winner_score']:.2f} "
        f"win_rates={result['win_rates']} "
        f"mean_scores={result['mean_scores']}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.max_turns < 1:
        parser.error("--max-turns must be >= 1")
    if args.matches < 0:
        parser.error("--matches must be >= 0")

    config = GameConfig(max_turns=args.max_turns)

    if args.visual:
        return _run_visual(args, config)
    if args.evolve:
        return _run_evolve(args, config)
    if args.tournament:
        return _run_tournament(args, config)
    return _run_headless(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
