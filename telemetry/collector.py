"""High-throughput telemetry sink and JSONL exporter for Cyber-Arena."""

from __future__ import annotations

import threading
from collections import deque
from pathlib import Path

from core.contracts import (
    GameConfig,
    MatchSummary,
    StaticMazeLayout,
    TelemetrySinkProtocol,
    TelemetryTick,
    dumps_contract,
)


class TelemetryCollector:
    """Bounded in-memory telemetry sink implementing ``TelemetrySinkProtocol``.

    Hot-path ``on_tick`` calls perform O(1) appends into a bounded
    ``collections.deque`` with zero JSON serialization overhead.
    """

    def __init__(self, max_buffered_ticks: int = 1000) -> None:
        if isinstance(max_buffered_ticks, bool) or not isinstance(max_buffered_ticks, int):
            raise TypeError("max_buffered_ticks must be an integer")
        if max_buffered_ticks < 0:
            raise ValueError(f"max_buffered_ticks must be >= 0, got {max_buffered_ticks}")

        self._max_buffered_ticks = max_buffered_ticks
        self._ticks: deque[TelemetryTick] = deque(maxlen=max_buffered_ticks)
        self._summaries: list[MatchSummary] = []
        self._current_match_id: str | None = None
        self._layout: StaticMazeLayout | None = None
        self._config: GameConfig | None = None
        self._total_ticks_seen: int = 0
        self._lock = threading.Lock()

    @property
    def max_buffered_ticks(self) -> int:
        return self._max_buffered_ticks

    @property
    def current_match_id(self) -> str | None:
        return self._current_match_id

    @property
    def layout(self) -> StaticMazeLayout | None:
        return self._layout

    @property
    def config(self) -> GameConfig | None:
        return self._config

    @property
    def total_ticks_seen(self) -> int:
        return self._total_ticks_seen

    def on_match_start(
        self,
        match_id: str,
        layout: StaticMazeLayout,
        config: GameConfig,
    ) -> None:
        """Record match metadata at the beginning of a simulation."""
        with self._lock:
            self._current_match_id = match_id
            self._layout = layout
            self._config = config

    def on_tick(self, tick: TelemetryTick) -> None:
        """Buffer a single tick in O(1) time without serialization."""
        with self._lock:
            self._ticks.append(tick)
            self._total_ticks_seen += 1

    def on_match_end(self, summary: MatchSummary) -> None:
        """Store the immutable match summary upon match completion."""
        with self._lock:
            self._summaries.append(summary)

    def get_ticks(self) -> list[TelemetryTick]:
        """Return a snapshot list of buffered ticks in chronological order."""
        with self._lock:
            return list(self._ticks)

    def get_summaries(self) -> list[MatchSummary]:
        """Return a snapshot list of recorded match summaries."""
        with self._lock:
            return list(self._summaries)

    def clear(self) -> None:
        """Reset all buffered ticks, summaries, and match metadata."""
        with self._lock:
            self._ticks.clear()
            self._summaries.clear()
            self._current_match_id = None
            self._layout = None
            self._config = None
            self._total_ticks_seen = 0

    def export_jsonl(
        self,
        path: Path | str,
        *,
        include_ticks: bool = True,
        include_summaries: bool = True,
    ) -> Path:
        """Serialize collected ticks and/or summaries to newline-delimited JSON.

        Uses ``core.contracts.dumps_contract`` outside the hot simulation path.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            ticks_snapshot = list(self._ticks) if include_ticks else []
            summaries_snapshot = list(self._summaries) if include_summaries else []

        with out_path.open("w", encoding="utf-8") as fh:
            for tick in ticks_snapshot:
                fh.write(dumps_contract(tick))
                fh.write("\n")
            for summary in summaries_snapshot:
                fh.write(dumps_contract(summary))
                fh.write("\n")

        return out_path


def _assert_protocol_conformance() -> None:
    # Static/import-time sanity check without instantiating heavy state.
    assert issubclass(TelemetryCollector, TelemetrySinkProtocol)
