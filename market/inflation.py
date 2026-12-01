"""Dynamic liquidity-driven inflation and reserve-price calculations."""

from __future__ import annotations

from collections.abc import Mapping
import math

from core.contracts import GameConfig, ITEM_CATALOG, ItemType


def _validate_non_negative_finite(name: str, value: float) -> float:
    """Validate that a numeric input is a finite, non-negative real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}"
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if fval < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return fval


def _validate_turn(turn: int) -> int:
    """Validate that turn is a non-negative integer (rejecting booleans)."""
    if isinstance(turn, bool) or not isinstance(turn, int):
        raise TypeError(f"turn must be an int, got {type(turn).__name__}")
    if turn < 0:
        raise ValueError(f"turn must be non-negative, got {turn!r}")
    return turn


def compute_inflation_multiplier(
    total_money_supply: float,
    config: GameConfig,
) -> float:
    """Compute smooth liquidity-based inflation multiplier floored at 0.5.

    Scales linearly around ``config.baseline_money_supply`` using
    ``config.inflation_alpha`` so high liquidity increases reserve prices while
    deflation never pushes the multiplier below ``0.5``.
    """
    supply = _validate_non_negative_finite("total_money_supply", total_money_supply)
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


def compute_idle_liquidity_tax(
    wallet: float,
    config: GameConfig,
) -> float:
    """Compute progressive idle-liquidity tax on wallet balances above threshold."""
    validated_wallet = _validate_non_negative_finite("wallet", wallet)
    if config.liquidity_tax_rate <= 0.0 or validated_wallet <= config.liquidity_tax_threshold:
        return 0.0

    excess = validated_wallet - config.liquidity_tax_threshold
    effective_rate = min(
        config.liquidity_tax_max_rate,
        config.liquidity_tax_rate
        * (1.0 + min(1.5, excess / max(1.0, config.liquidity_tax_threshold))),
    )
    tax = min(excess, round(excess * effective_rate, 2))
    return max(0.0, float(tax))


def compute_turn_liquidity_taxes(
    turn: int,
    agent_wallets: Mapping[str, float],
    config: GameConfig,
) -> dict[str, float]:
    """Compute per-agent idle-liquidity taxes for the given turn when due."""
    validated_turn = _validate_turn(turn)
    if (
        config.liquidity_tax_rate <= 0.0
        or validated_turn <= 0
        or validated_turn % max(1, config.liquidity_tax_interval) != 0
    ):
        return {}

    return {
        aid: tax
        for aid, w in agent_wallets.items()
        if (tax := compute_idle_liquidity_tax(w, config)) > 0.0
    }
