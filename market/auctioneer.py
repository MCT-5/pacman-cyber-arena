"""Deterministic in-memory Vickrey and Dutch auctioneer implementing MarketProtocol."""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

from core.contracts import (
    AuctionLot,
    AuctionOrderBook,
    AuctionResult,
    AuctionStatus,
    AuctionTrigger,
    AuctionType,
    Bid,
    GameConfig,
    ITEM_CATALOG,
    ItemType,
    PublicAuctionState,
)
from market.inflation import (
    compute_dynamic_reserve_price,
    compute_inflation_multiplier,
    compute_turn_liquidity_taxes,
)

_ALL_ITEMS: tuple[ItemType, ...] = (
    ItemType.POWER_PELLET,
    ItemType.EXTRA_LIFE,
    ItemType.SONAR_RADAR,
    ItemType.GHOST_BRIBE,
    ItemType.EMP_SABOTAGE,
)

_EMERGENCY_ITEM_WEIGHTS: tuple[float, ...] = (0.075, 0.70, 0.075, 0.075, 0.075)

_INITIAL_AVG_PRICE: float = round(
    sum(ITEM_CATALOG[item].base_price for item in _ALL_ITEMS) / len(_ALL_ITEMS),
    4,
)


def _is_valid_wallet(wallet: float, required: float = 0.0) -> bool:
    """Return True if wallet and required amount are finite non-negative numbers with wallet >= required."""
    if isinstance(wallet, bool) or not isinstance(wallet, (int, float)):
        return False
    if isinstance(required, bool) or not isinstance(required, (int, float)):
        return False
    fval = float(wallet)
    freq = float(required)
    return (
        math.isfinite(fval)
        and math.isfinite(freq)
        and fval >= 0.0
        and freq >= 0.0
        and fval >= freq
    )


def _validate_turn(turn: int) -> int:
    """Validate non-negative integer turn index."""
    if isinstance(turn, bool) or not isinstance(turn, int):
        raise TypeError(f"turn must be an int, got {type(turn).__name__}")
    if turn < 0:
        raise ValueError(f"turn must be non-negative, got {turn}")
    return turn


class Auctioneer:
    """Deterministic state machine for periodic/emergency Vickrey & Dutch auctions."""

    def __init__(self, config: GameConfig | None = None, seed: int = 0) -> None:
        self._config: GameConfig = config if config is not None else GameConfig()
        self._seed: int = seed
        self._rng: random.Random = random.Random(seed)
        self._current_lot: AuctionLot | None = None
        self._bids: dict[str, Bid] = {}
        self._history: list[AuctionResult] = []
        self._cleared_prices: deque[float] = deque(maxlen=10)
        self._average_market_price: float = _INITIAL_AVG_PRICE
        self._auction_counter: int = 0
        self._last_emergency_turn: int | None = None
        self._item_bag: list[ItemType] = []
        self.reset(self._config, seed=seed)

    def reset(self, config: GameConfig, seed: int = 0) -> None:
        """Reset market state, RNG, history, and rolling average price."""
        self._config = config
        self._seed = seed
        self._rng = random.Random(seed)
        self._current_lot = None
        self._bids.clear()
        self._history.clear()
        window = max(1, int(config.roi_window_turns))
        self._cleared_prices = deque(maxlen=window)
        self._average_market_price = _INITIAL_AVG_PRICE
        self._auction_counter = 0
        self._last_emergency_turn = None
        self._item_bag.clear()

    def compute_reserve_price(
        self,
        item_type: ItemType,
        total_money_supply: float,
    ) -> float:
        """Compute dynamic reserve price adjusted for current money supply."""
        return compute_dynamic_reserve_price(
            item_type, total_money_supply, self._config
        )

    def compute_liquidity_taxes(
        self,
        turn: int,
        agent_wallets: Mapping[str, float],
    ) -> MappingProxyType[str, float]:
        """Compute progressive idle-liquidity taxes for the current turn."""
        return MappingProxyType(
            compute_turn_liquidity_taxes(turn, agent_wallets, self._config)
        )

    def _select_item(self, trigger: AuctionTrigger) -> ItemType:
        """Select item deterministically: bias EXTRA_LIFE on emergency, cycle all 5 periodically."""
        if trigger is AuctionTrigger.EMERGENCY:
            return self._rng.choices(_ALL_ITEMS, weights=_EMERGENCY_ITEM_WEIGHTS, k=1)[0]
        if not self._item_bag:
            self._item_bag = list(_ALL_ITEMS)
            self._rng.shuffle(self._item_bag)
        return self._item_bag.pop()

    @staticmethod
    def _to_public_state(lot: AuctionLot) -> PublicAuctionState:
        """Project internal AuctionLot to anti-cheat PublicAuctionState."""
        return PublicAuctionState(
            auction_id=lot.auction_id,
            auction_type=lot.auction_type,
            item_type=lot.item_type,
            item_category=lot.item_category,
            reserve_price=lot.reserve_price,
            current_price=lot.current_price,
            ticks_remaining=lot.ticks_remaining,
            inflation_multiplier=lot.inflation_multiplier,
            status=lot.status,
        )

    def maybe_open_auction(
        self,
        turn: int,
        total_money_supply: float,
        low_life_count: int = 0,
    ) -> PublicAuctionState | None:
        """Return existing open auction or open a periodic/emergency auction if triggered."""
        _validate_turn(turn)
        if self._current_lot is not None and self._current_lot.status is AuctionStatus.OPEN:
            return self._to_public_state(self._current_lot)

        interval = self._config.auction_interval
        is_periodic = interval > 0 and turn > 0 and turn % interval == 0

        cooldown_ok = (
            self._last_emergency_turn is None
            or (turn - self._last_emergency_turn) >= self._config.emergency_cooldown_turns
        )
        is_emergency = (
            low_life_count >= self._config.emergency_low_life_agents and cooldown_ok
        )

        if not is_periodic and not is_emergency:
            return None

        trigger = (
            AuctionTrigger.PERIODIC if is_periodic else AuctionTrigger.EMERGENCY
        )
        if trigger is AuctionTrigger.EMERGENCY:
            self._last_emergency_turn = turn

        auction_type = (
            AuctionType.VICKREY
            if self._auction_counter % 2 == 0
            else AuctionType.DUTCH
        )
        self._auction_counter += 1
        auction_id = f"auction_{self._auction_counter:04d}"

        item_type = self._select_item(trigger)
        inflation_mult = compute_inflation_multiplier(total_money_supply, self._config)
        reserve_price = compute_dynamic_reserve_price(
            item_type, total_money_supply, self._config
        )

        if auction_type is AuctionType.VICKREY:
            ticks_remaining = max(1, int(self._config.vickrey_window_ticks))
            current_price = reserve_price
        else:
            ticks_remaining = max(1, int(self._config.dutch_duration_ticks))
            current_price = (
                reserve_price if ticks_remaining <= 1 else round(reserve_price * 2.0, 2)
            )

        self._current_lot = AuctionLot(
            auction_id=auction_id,
            auction_type=auction_type,
            item_type=item_type,
            item_category=ITEM_CATALOG[item_type].category,
            reserve_price=reserve_price,
            current_price=current_price,
            ticks_remaining=ticks_remaining,
            inflation_multiplier=inflation_mult,
            status=AuctionStatus.OPEN,
            trigger=trigger,
            open_turn=turn,
        )
        self._bids.clear()
        return self._to_public_state(self._current_lot)

    def submit_bid(
        self,
        bid: Bid,
        agent_wallet: float,
    ) -> bool:
        """Validate and record/replace an agent's bid for the currently open auction."""
        lot = self._current_lot
        if lot is None or lot.status is not AuctionStatus.OPEN:
            return False
        if bid.auction_id != lot.auction_id:
            return False
        if not _is_valid_wallet(agent_wallet, bid.amount):
            return False

        if lot.auction_type is AuctionType.DUTCH:
            if not bid.accept_dutch:
                return False
            if bid.amount + 1e-9 < lot.current_price:
                return False
            if not _is_valid_wallet(agent_wallet, max(lot.current_price, bid.amount)):
                return False

        self._bids[bid.agent_id] = bid
        return True

    def _finalize_auction(
        self,
        lot: AuctionLot,
        status: AuctionStatus,
        winner_id: str | None,
        clearing_price: float,
        winning_bid: float,
        second_price: float | None,
        bids: tuple[Bid, ...],
        turn: int,
    ) -> tuple[AuctionOrderBook, AuctionResult]:
        """Record final auction result, update rolling price average, and close lot."""
        result = AuctionResult(
            auction_id=lot.auction_id,
            auction_type=lot.auction_type,
            item_type=lot.item_type,
            winner_id=winner_id,
            clearing_price=clearing_price,
            winning_bid=winning_bid,
            second_price=second_price,
            all_bids_count=len(bids),
            resolved_turn=turn,
            bids=bids,
        )
        order_book = AuctionOrderBook(
            auction_id=lot.auction_id,
            auction_type=lot.auction_type,
            item_type=lot.item_type,
            reserve_price=lot.reserve_price,
            current_price=(
                clearing_price if status is AuctionStatus.CLEARED else lot.current_price
            ),
            status=status,
            bids=bids,
            result=result,
        )
        self._history.append(result)
        if status is AuctionStatus.CLEARED and winner_id is not None:
            self._cleared_prices.append(clearing_price)
            self._average_market_price = round(
                sum(self._cleared_prices) / len(self._cleared_prices),
                4,
            )
        self._current_lot = None
        self._bids.clear()
        return order_book, result

    def _step_vickrey(
        self,
        lot: AuctionLot,
        turn: int,
        agent_wallets: Mapping[str, float],
    ) -> tuple[AuctionOrderBook, AuctionResult | None]:
        """Advance or clear a sealed-bid second-price Vickrey auction."""
        surviving = sorted(
            (
                bid
                for bid in self._bids.values()
                if bid.agent_id in agent_wallets
                and _is_valid_wallet(agent_wallets[bid.agent_id], bid.amount)
            ),
            key=lambda b: b.agent_id,
        )
        self._bids = {bid.agent_id: bid for bid in surviving}
        surviving_tuple = tuple(surviving)
        new_ticks = lot.ticks_remaining - 1

        if new_ticks > 0:
            self._current_lot = replace(lot, ticks_remaining=new_ticks)
            order_book = AuctionOrderBook(
                auction_id=lot.auction_id,
                auction_type=lot.auction_type,
                item_type=lot.item_type,
                reserve_price=lot.reserve_price,
                current_price=lot.current_price,
                status=AuctionStatus.OPEN,
                bids=surviving_tuple,
                result=None,
            )
            return order_book, None

        eligible = [bid for bid in surviving if bid.amount >= lot.reserve_price]
        if not eligible:
            return self._finalize_auction(
                lot=lot,
                status=AuctionStatus.EXPIRED,
                winner_id=None,
                clearing_price=0.0,
                winning_bid=0.0,
                second_price=None,
                bids=surviving_tuple,
                turn=turn,
            )

        max_bid = max(bid.amount for bid in eligible)
        tied = [bid for bid in eligible if bid.amount == max_bid]
        winner_bid = tied[turn % len(tied)]

        if len(eligible) == 1:
            second_price: float | None = None
            clearing_price = lot.reserve_price
        else:
            second_highest = max(
                bid.amount for bid in eligible if bid.agent_id != winner_bid.agent_id
            )
            second_price = second_highest
            clearing_price = max(second_highest, lot.reserve_price)

        return self._finalize_auction(
            lot=lot,
            status=AuctionStatus.CLEARED,
            winner_id=winner_bid.agent_id,
            clearing_price=clearing_price,
            winning_bid=winner_bid.amount,
            second_price=second_price,
            bids=surviving_tuple,
            turn=turn,
        )

    def _step_dutch(
        self,
        lot: AuctionLot,
        turn: int,
        agent_wallets: Mapping[str, float],
    ) -> tuple[AuctionOrderBook, AuctionResult | None]:
        """Advance descending-price Dutch clock or clear immediately on first valid claim."""
        claims = sorted(
            (
                bid
                for bid in self._bids.values()
                if bid.agent_id in agent_wallets
                and bid.accept_dutch
                and _is_valid_wallet(
                    agent_wallets[bid.agent_id],
                    max(lot.current_price, bid.amount),
                )
            ),
            key=lambda b: b.agent_id,
        )

        if claims:
            winner_bid = claims[turn % len(claims)]
            clearing_price = lot.current_price
            return self._finalize_auction(
                lot=lot,
                status=AuctionStatus.CLEARED,
                winner_id=winner_bid.agent_id,
                clearing_price=clearing_price,
                winning_bid=clearing_price,
                second_price=None,
                bids=tuple(claims),
                turn=turn,
            )

        self._bids.clear()
        new_ticks = lot.ticks_remaining - 1
        if new_ticks <= 0:
            return self._finalize_auction(
                lot=lot,
                status=AuctionStatus.EXPIRED,
                winner_id=None,
                clearing_price=0.0,
                winning_bid=0.0,
                second_price=None,
                bids=(),
                turn=turn,
            )

        total_ticks = max(1, int(self._config.dutch_duration_ticks))
        start_price = round(lot.reserve_price * 2.0, 2)
        if total_ticks <= 1:
            next_price = lot.reserve_price
        else:
            fraction = (new_ticks - 1) / (total_ticks - 1)
            next_price = max(
                lot.reserve_price,
                round(
                    lot.reserve_price + (start_price - lot.reserve_price) * fraction,
                    2,
                ),
            )

        self._current_lot = replace(
            lot,
            current_price=next_price,
            ticks_remaining=new_ticks,
        )
        order_book = AuctionOrderBook(
            auction_id=lot.auction_id,
            auction_type=lot.auction_type,
            item_type=lot.item_type,
            reserve_price=lot.reserve_price,
            current_price=next_price,
            status=AuctionStatus.OPEN,
            bids=(),
            result=None,
        )
        return order_book, None

    def step_auction(
        self,
        turn: int,
        agent_wallets: Mapping[str, float],
    ) -> tuple[AuctionOrderBook | None, AuctionResult | None]:
        """Advance the currently open auction by one turn and settle if completed."""
        _validate_turn(turn)
        lot = self._current_lot
        if lot is None or lot.status is not AuctionStatus.OPEN:
            return None, None

        if lot.auction_type is AuctionType.VICKREY:
            return self._step_vickrey(lot, turn, agent_wallets)
        return self._step_dutch(lot, turn, agent_wallets)

    def get_public_state(self) -> PublicAuctionState | None:
        """Return sanitized PublicAuctionState if an auction is currently open."""
        if self._current_lot is None or self._current_lot.status is not AuctionStatus.OPEN:
            return None
        return self._to_public_state(self._current_lot)

    def get_average_market_price(self) -> float:
        """Return rolling average clearing price (initialized to mean catalog base price)."""
        return self._average_market_price

    def get_history(self) -> tuple[AuctionResult, ...]:
        """Return immutable tuple of all settled/expired AuctionResult records."""
        return tuple(self._history)
