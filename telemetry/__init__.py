"""Lane 4 (Telemetry): collectors, headless runner, analytics, and live dashboard."""

from __future__ import annotations

from .analytics import (
    AnalyticsEngine,
    compute_gini_index,
    compute_item_roi,
    compute_win_rates_by_generation,
)
from .collector import TelemetryCollector
from .dashboard import DashboardServer
from .headless import HeadlessBatchReport, HeadlessRunner

__all__ = [
    "AnalyticsEngine",
    "DashboardServer",
    "HeadlessBatchReport",
    "HeadlessRunner",
    "TelemetryCollector",
    "compute_gini_index",
    "compute_item_roi",
    "compute_win_rates_by_generation",
]
