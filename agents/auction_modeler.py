"""Observation-only opponent liquidity and clearing-ratio modeler for auctions."""

from __future__ import annotations

import math
from collections import deque

from core.contracts import (
    AgentObservation,
    AuctionType,
    GameConfig,
    ITEM_CATALOG,
    PublicAuctionState,
)


class OpponentAuctionModeler:
    """Tracks public auction outcomes and visible rivals without hidden wallet access."""

    __slots__ = (
        "_config",
        "_seen_auction_ids",
        "_seen_reserves",
        "_win_counts",
        "_total_spend",
        "_estimated_liquidity",
        "_last_observed_turn",
        "_clearing_ratios",
        "_observed_count",
    )

    def __init__(self, config: GameConfig | None = None) -> None:
        self._config = config if config is not None else GameConfig()
        self._seen_auction_ids: set[str] = set()
        self._seen_reserves: dict[str, float] = {}
        self._win_counts: dict[str, int] = {}
        self._total_spend: dict[str, float] = {}
        self._estimated_liquidity: dict[str, float] = {}
        self._last_observed_turn: int = 0
        self._clearing_ratios: deque[float] = deque(maxlen=24)
        self._observed_count: int = 0

    def observe(self, observation: AgentObservation) -> None:
        """Update rival liquidity estimates and empirical clearing ratios from public signals."""
        self_id = observation.self_state.agent_id
        turn = observation.turn
        elapsed = max(0, turn - self._last_observed_turn)
        if turn > self._last_observed_turn:
            self._last_observed_turn = turn

        # Register visible rivals if unseen.
        init_wallet = float(self._config.initial_wallet)
        for rival in observation.visible_agents:
            if rival.agent_id != self_id and rival.agent_id not in self._estimated_liquidity:
                self._estimated_liquidity[rival.agent_id] = init_wallet

        # Conservative per-turn coin drift across known rivals.
        if elapsed > 0 and self._estimated_liquidity:
            drift = elapsed * 0.5 * float(self._config.coin_reward)
            max_cap = max(init_wallet * 8.0, 250.0)
            for rid, liq in self._estimated_liquidity.items():
                self._estimated_liquidity[rid] = min(max_cap, round(liq + drift, 6))

        if observation.public_auction is not None:
            auc = observation.public_auction
            self._seen_reserves[auc.auction_id] = float(auc.reserve_price)

        summary = observation.last_auction_summary
        if summary is not None and summary.auction_id not in self._seen_auction_ids:
            self._seen_auction_ids.add(summary.auction_id)
            self._observed_count += 1

            reserve_ref = max(
                1.0,
                self._seen_reserves.get(
                    summary.auction_id,
                    float(ITEM_CATALOG[summary.item_type].base_price),
                ),
            )
            if summary.winner_id is not None:
                clearing = max(0.0, float(summary.clearing_price))
                self._clearing_ratios.append(min(3.0, clearing / reserve_ref))
                if summary.winner_id != self_id:
                    wid = summary.winner_id
                    self._win_counts[wid] = self._win_counts.get(wid, 0) + 1
                    self._total_spend[wid] = round(
                        self._total_spend.get(wid, 0.0) + clearing,
                        6,
                    )
                    cur_liq = self._estimated_liquidity.get(wid, init_wallet)
                    self._estimated_liquidity[wid] = max(
                        0.0,
                        round(cur_liq - clearing, 6),
                    )
            else:
                self._clearing_ratios.append(0.8)

    def estimate_rival_liquidity(self, rival_id: str) -> float:
        """Return estimated wallet liquidity for ``rival_id``."""
        return self._estimated_liquidity.get(rival_id, float(self._config.initial_wallet))

    def max_estimated_rival_liquidity(self) -> float:
        """Return maximum estimated liquidity across observed rivals."""
        if self._estimated_liquidity:
            return max(self._estimated_liquidity.values())
        return float(self._config.initial_wallet)

    def observed_auction_count(self) -> int:
        """Return total unique resolved auctions observed."""
        return self._observed_count

    def compute_bid_shade_factor(
        self,
        auction: PublicAuctionState,
        own_wallet: float,
        valuation: float,
    ) -> float:
        """Compute bounded bid shading factor in [0.65, 1.25] from rival liquidity & ratios."""
        max_rival = self.max_estimated_rival_liquidity()
        avg_ratio = (
            sum(self._clearing_ratios) / len(self._clearing_ratios)
            if self._clearing_ratios
            else 1.0
        )

        factor = 1.0
        if own_wallet > 0.0:
            if max_rival < 0.75 * own_wallet:
                factor -= 0.15
            elif max_rival >= auction.current_price and max_rival >= 0.90 * own_wallet:
                factor += 0.15 if auction.auction_type is AuctionType.DUTCH else 0.12

        if avg_ratio < 1.05:
            factor -= 0.10
        elif avg_ratio > 1.30:
            factor += 0.08

        if (
            auction.auction_type is AuctionType.DUTCH
            and valuation > auction.reserve_price * 1.4
            and max_rival >= auction.current_price
        ):
            factor += 0.05

        if not math.isfinite(factor):
            return 1.0
        return min(1.25, max(0.65, round(factor, 6)))
