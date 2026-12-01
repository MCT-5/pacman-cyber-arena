"""Economic metrics, win-rate analytics, and Matplotlib chart generation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import seaborn as sns  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    sns = None

from core.contracts import (
    BehaviorProfile,
    DecisionLogRecord,
    ItemType,
    MatchSummary,
)

_CYBER_BG = "#0b0f17"
_CYBER_PANEL = "#131a26"
_CYBER_GRID = "#263248"
_CYBER_TEXT = "#e6edf3"
_PROFILE_COLORS: dict[BehaviorProfile, str] = {
    BehaviorProfile.PREDATOR: "#ff2e63",
    BehaviorProfile.SPECULATOR: "#00f5d4",
    BehaviorProfile.SURVIVOR: "#fee440",
    BehaviorProfile.BALANCED: "#7b2cbf",
}


def compute_gini_index(values: Sequence[float]) -> float:
    """Compute the discrete Gini inequality coefficient in ``[0.0, 1.0)``.

    Returns ``0.0`` for empty sequences, all-zero inputs, single-element inputs,
    or perfectly equal distributions.
    """
    if len(values) == 0:
        return 0.0

    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Gini values must be finite numbers")
    if np.any(arr < 0.0):
        raise ValueError("Gini values must be non-negative")

    total = float(np.sum(arr))
    n = arr.size
    if n <= 1 or total <= 0.0:
        return 0.0

    sorted_arr = np.sort(arr)
    indices = np.arange(1, n + 1, dtype=np.float64)
    gini = float(np.sum((2.0 * indices - n - 1.0) * sorted_arr) / (n * total))
    if gini < 0.0:
        return 0.0
    max_theoretical = (n - 1.0) / n
    return min(gini, max_theoretical)


def compute_item_roi(records: Sequence[DecisionLogRecord]) -> dict[ItemType, float]:
    """Compute mean realized ROI grouped by ``ItemType`` for item-linked decisions."""
    grouped: dict[ItemType, list[float]] = defaultdict(list)
    for record in records:
        if record.item_type is not None:
            grouped[record.item_type].append(float(record.realized_roi))

    return {
        item_type: float(np.mean(np.asarray(rois, dtype=np.float64)))
        for item_type, rois in grouped.items()
    }


def _winner_profile(summary: MatchSummary) -> BehaviorProfile | None:
    if not summary.standings:
        return None
    for standing in summary.standings:
        if standing.agent_id == summary.winner_id:
            return standing.profile
    return min(summary.standings, key=lambda s: s.rank).profile


def compute_win_rates_by_generation(
    summaries: Sequence[MatchSummary],
) -> dict[int, dict[BehaviorProfile, float]]:
    """Compute per-generation win rates for every ``BehaviorProfile``."""
    by_gen: dict[int, list[MatchSummary]] = defaultdict(list)
    for summary in summaries:
        by_gen[summary.generation].append(summary)

    result: dict[int, dict[BehaviorProfile, float]] = {}
    for generation in sorted(by_gen):
        gen_summaries = by_gen[generation]
        counts: dict[BehaviorProfile, int] = {p: 0 for p in BehaviorProfile}
        valid_matches = 0
        for summary in gen_summaries:
            profile = _winner_profile(summary)
            if profile is not None:
                counts[profile] += 1
                valid_matches += 1
        denom = valid_matches if valid_matches > 0 else len(gen_summaries)
        result[generation] = {
            profile: (counts[profile] / denom if denom > 0 else 0.0)
            for profile in BehaviorProfile
        }
    return result


def _style_axes(fig: matplotlib.figure.Figure, ax: matplotlib.axes.Axes) -> None:
    fig.patch.set_facecolor(_CYBER_BG)
    ax.set_facecolor(_CYBER_PANEL)
    ax.tick_params(colors=_CYBER_TEXT, labelsize=9)
    ax.xaxis.label.set_color(_CYBER_TEXT)
    ax.yaxis.label.set_color(_CYBER_TEXT)
    ax.title.set_color(_CYBER_TEXT)
    for spine in ax.spines.values():
        spine.set_color(_CYBER_GRID)
    ax.grid(True, color=_CYBER_GRID, linestyle="--", linewidth=0.6, alpha=0.7)


class AnalyticsEngine:
    """Generates Cyber-Arena Matplotlib PNG analytics charts using ``Agg`` backend."""

    def __init__(self, dpi: int = 120) -> None:
        self._dpi = dpi
        if sns is not None:  # pragma: no cover - optional styling enhancement
            sns.set_style("darkgrid")

    def plot_win_rate_evolution(
        self,
        summaries: Sequence[MatchSummary],
        output_path: Path | str,
    ) -> Path:
        """Render and save win-rate evolution across generations as a PNG chart."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        win_rates = compute_win_rates_by_generation(summaries)

        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=self._dpi)
        try:
            _style_axes(fig, ax)
            if not win_rates:
                ax.text(
                    0.5,
                    0.5,
                    "No match data available",
                    ha="center",
                    va="center",
                    color=_CYBER_TEXT,
                    transform=ax.transAxes,
                )
            else:
                generations = sorted(win_rates)
                for profile in BehaviorProfile:
                    series = [win_rates[g][profile] for g in generations]
                    ax.plot(
                        generations,
                        series,
                        marker="o",
                        linewidth=2.0,
                        label=profile.value,
                        color=_PROFILE_COLORS.get(profile, "#00f5d4"),
                    )
                legend = ax.legend(facecolor=_CYBER_PANEL, edgecolor=_CYBER_GRID)
                for text in legend.get_texts():
                    text.set_color(_CYBER_TEXT)
                ax.set_xticks(generations)

            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("Generation")
            ax.set_ylabel("Win Rate")
            ax.set_title("Cyber-Arena: Win Rate Evolution by Profile")
            fig.tight_layout()
            fig.savefig(out, dpi=self._dpi, facecolor=fig.get_facecolor())
        finally:
            plt.close(fig)
        return out

    def plot_wealth_gini(
        self,
        gini_series: Sequence[float] | Mapping[int, float],
        output_path: Path | str,
    ) -> Path:
        """Render and save wealth inequality (Gini index) trajectory as a PNG chart."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        if isinstance(gini_series, Mapping):
            xs = sorted(gini_series.keys())
            ys = [float(gini_series[x]) for x in xs]
        else:
            ys = [float(v) for v in gini_series]
            xs = list(range(len(ys)))

        fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=self._dpi)
        try:
            _style_axes(fig, ax)
            if not ys:
                ax.text(
                    0.5,
                    0.5,
                    "No wealth Gini data available",
                    ha="center",
                    va="center",
                    color=_CYBER_TEXT,
                    transform=ax.transAxes,
                )
            else:
                ax.plot(xs, ys, marker="s", markersize=4, linewidth=2.0, color="#00f5d4")
                ax.fill_between(xs, ys, 0.0, color="#00f5d4", alpha=0.15)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("Step / Match Index")
            ax.set_ylabel("Gini Index")
            ax.set_title("Cyber-Arena: Wealth Inequality (Gini Index)")
            fig.tight_layout()
            fig.savefig(out, dpi=self._dpi, facecolor=fig.get_facecolor())
        finally:
            plt.close(fig)
        return out

    def plot_item_roi(
        self,
        records: Sequence[DecisionLogRecord],
        output_path: Path | str,
    ) -> Path:
        """Render and save mean realized ROI per auction item as a PNG bar chart."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        roi_by_item = compute_item_roi(records)

        fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=self._dpi)
        try:
            _style_axes(fig, ax)
            if not roi_by_item:
                ax.text(
                    0.5,
                    0.5,
                    "No item ROI records available",
                    ha="center",
                    va="center",
                    color=_CYBER_TEXT,
                    transform=ax.transAxes,
                )
            else:
                items = list(roi_by_item.keys())
                labels = [item.value for item in items]
                values = [roi_by_item[item] for item in items]
                colors = ["#39ff14" if val >= 0.0 else "#ff2e63" for val in values]
                ax.bar(labels, values, color=colors, edgecolor=_CYBER_TEXT, linewidth=0.6)
                ax.axhline(0.0, color=_CYBER_TEXT, linewidth=0.8, alpha=0.6)
                ax.tick_params(axis="x", rotation=15)

            ax.set_xlabel("Auction Item Type")
            ax.set_ylabel("Mean Realized ROI")
            ax.set_title("Cyber-Arena: Auction Item Realized ROI")
            fig.tight_layout()
            fig.savefig(out, dpi=self._dpi, facecolor=fig.get_facecolor())
        finally:
            plt.close(fig)
        return out

    def generate_all_charts(
        self,
        summaries: Sequence[MatchSummary],
        records: Sequence[DecisionLogRecord],
        output_dir: Path | str,
        gini_series: Sequence[float] | Mapping[int, float] | None = None,
    ) -> dict[str, Path]:
        """Generate all analytics PNG charts into ``output_dir`` and return their paths."""
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        derived_gini: Sequence[float] | Mapping[int, float]
        if gini_series is not None:
            derived_gini = gini_series
        else:
            derived_gini = [
                compute_gini_index([max(0.0, s.final_wallet) for s in summary.standings])
                for summary in summaries
                if summary.standings
            ]

        return {
            "win_rate_evolution": self.plot_win_rate_evolution(
                summaries, target_dir / "win_rate_evolution.png"
            ),
            "wealth_gini": self.plot_wealth_gini(
                derived_gini, target_dir / "wealth_gini.png"
            ),
            "item_roi": self.plot_item_roi(
                records, target_dir / "item_roi.png"
            ),
        }
