"""Dynamic liquidity-driven inflation and reserve-price calculations."""

from __future__ import annotations

import math

from core.contracts import GameConfig, ITEM_CATALOG, ItemType


def _validate_money_supply(total_money_supply: float) -> float:
    """Validate that total_money_supply is a finite, non-negative real number."""
    if isinstance(total_money_supply, bool) or not isinstance(
        total_money_supply, (int, float)
    ):
        raise TypeError(
            f"total_money_supply must be a real number, got {type(total_money_supply).__name__}"
        )
    value = float(total_money_supply)
    if not math.isfinite(value):
        raise ValueError(f"total_money_supply must be finite, got {total_money_supply!r}")
    if value < 0.0:
        raise ValueError(
            f"total_money_supply must be non-negative, got {total_money_supply!r}"
        )
    return value


def compute_inflation_multiplier(
    total_money_supply: float,
    config: GameConfig,
) -> float:
    """Compute smooth liquidity-based inflation multiplier floored at 0.5.

    Scales linearly around ``config.baseline_money_supply`` using
    ``config.inflation_alpha`` so high liquidity increases reserve prices while
    deflation never pushes the multiplier below ``0.5``.
    """
    supply = _validate_money_supply(total_money_supply)
    baseline = max(1.0, float(config.baseline_money_supply))
    ratio = supply / baseline
    multiplier = 1.0 + float(config.inflation_alpha) * (ratio - 1.0)
    return max(0.5, multiplier)


def compute_dynamic_reserve_price(
    item_type: ItemType,
    total_money_supply: float,
    config: GameConfig,
) -> float:
    """Compute reserve price for an item scaled by market inflation.

    Multiplies ``ITEM_CATALOG[item_type].base_price`` by the inflation
    multiplier, rounds to 2 decimal places, and enforces a minimum of ``1.0``.
    """
    spec = ITEM_CATALOG[item_type]
    multiplier = compute_inflation_multiplier(total_money_supply, config)
    scaled = round(spec.base_price * multiplier, 2)
    return max(1.0, scaled)
