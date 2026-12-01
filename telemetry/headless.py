"""Decoupled headless batch simulation runner for Cyber-Arena."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from core.contracts import (
    BehaviorProfile,
    GameConfig,
    MatchSummary,
    StaticMazeLayout,
    TelemetrySinkProtocol,
    TelemetryTick,
)

from .collector import TelemetryCollector


class _NullTelemetrySink:
    """Zero-overhead no-op ``TelemetrySinkProtocol`` for maximum headless throughput."""

    def on_match_start(
        self,
        match_id: str,
        layout: StaticMazeLayout,
        config: GameConfig,
    ) -> None:
        return None

    def on_tick(self, tick: TelemetryTick) -> None:
        return None

    def on_match_end(self, summary: MatchSummary) -> None:
        return None


@dataclass(frozen=True, slots=True)
class HeadlessBatchReport:
    """Aggregate throughput and competitive outcome report for a batch of matches."""

    total_matches: int
    elapsed_seconds: float
    matches_per_sec: float
    mean_winner_score: float
    win_counts_by_profile: dict[BehaviorProfile, int]
    summaries: tuple[MatchSummary, ...]


def _extract_winner_stats(summary: MatchSummary) -> tuple[float | None, BehaviorProfile | None]:
    """Return ``(final_score, profile)`` for the winning agent in ``summary``."""
    if not summary.standings:
        return None, None
    for standing in summary.standings:
        if standing.agent_id == summary.winner_id:
            return float(standing.final_score), standing.profile
    best = min(summary.standings, key=lambda s: s.rank)
    return float(best.final_score), best.profile


class HeadlessRunner:
    """Executes headless batches and multi-generation runs via an injected ``match_fn``.

    Completely decoupled from ``engine/`` and ``arena.py``: callers provide
    ``match_fn(seed, generation, sink) -> MatchSummary``.
    """

    def __init__(
        self,
        match_fn: Callable[[int, int, TelemetrySinkProtocol], MatchSummary],
        sink: TelemetrySinkProtocol | None = None,
    ) -> None:
        if not callable(match_fn):
            raise TypeError("match_fn must be callable")
        self._match_fn = match_fn
        self._sink = sink
        self._null_sink = _NullTelemetrySink()
        self.last_collector: TelemetryCollector | None = None

    def _resolve_sink(self, collect_ticks: bool) -> TelemetrySinkProtocol:
        if self._sink is not None:
            return self._sink
        if collect_ticks:
            collector = TelemetryCollector()
            self.last_collector = collector
            return collector
        self.last_collector = None
        return self._null_sink

    def run_batch(
        self,
        num_matches: int,
        base_seed: int = 0,
        generation: int = 0,
        collect_ticks: bool = False,
    ) -> HeadlessBatchReport:
        """Run ``num_matches`` sequential headless matches and aggregate statistics."""
        if isinstance(num_matches, bool) or not isinstance(num_matches, int):
            raise TypeError("num_matches must be an integer")
        if num_matches < 0:
            raise ValueError(f"num_matches must be >= 0, got {num_matches}")

        win_counts: dict[BehaviorProfile, int] = {profile: 0 for profile in BehaviorProfile}
        if num_matches == 0:
            return HeadlessBatchReport(
                total_matches=0,
                elapsed_seconds=0.0,
                matches_per_sec=0.0,
                mean_winner_score=0.0,
                win_counts_by_profile=win_counts,
                summaries=(),
            )

        active_sink = self._resolve_sink(collect_ticks)
        summaries: list[MatchSummary] = []
        winner_scores: list[float] = []

        start_ts = time.perf_counter()
        for offset in range(num_matches):
            seed = base_seed + offset
            summary = self._match_fn(seed, generation, active_sink)
            summaries.append(summary)
            winner_score, winner_profile = _extract_winner_stats(summary)
            if winner_score is not None:
                winner_scores.append(winner_score)
            if winner_profile is not None:
                win_counts[winner_profile] = win_counts.get(winner_profile, 0) + 1
        elapsed = max(time.perf_counter() - start_ts, 1e-9)

        mean_score = sum(winner_scores) / len(winner_scores) if winner_scores else 0.0
        return HeadlessBatchReport(
            total_matches=num_matches,
            elapsed_seconds=elapsed,
            matches_per_sec=num_matches / elapsed,
            mean_winner_score=mean_score,
            win_counts_by_profile=win_counts,
            summaries=tuple(summaries),
        )

    def run_generations(
        self,
        num_generations: int,
        matches_per_generation: int,
        base_seed: int = 0,
        start_generation: int = 0,
        collect_ticks: bool = False,
        on_generation_end: Callable[[int, HeadlessBatchReport], None] | None = None,
    ) -> list[HeadlessBatchReport]:
        """Run ``num_generations`` batches sequentially, advancing seeds and generations."""
        if isinstance(num_generations, bool) or not isinstance(num_generations, int):
            raise TypeError("num_generations must be an integer")
        if num_generations < 0:
            raise ValueError(f"num_generations must be >= 0, got {num_generations}")
        if isinstance(matches_per_generation, bool) or not isinstance(matches_per_generation, int):
            raise TypeError("matches_per_generation must be an integer")
        if matches_per_generation < 0:
            raise ValueError(
                f"matches_per_generation must be >= 0, got {matches_per_generation}"
            )

        reports: list[HeadlessBatchReport] = []
        for gen_offset in range(num_generations):
            generation = start_generation + gen_offset
            gen_seed = base_seed + gen_offset * matches_per_generation
            report = self.run_batch(
                num_matches=matches_per_generation,
                base_seed=gen_seed,
                generation=generation,
                collect_ticks=collect_ticks,
            )
            reports.append(report)
            if on_generation_end is not None:
                on_generation_end(generation, report)
        return reports
