"""Comprehensive unit & isolation tests for Lane 2 (market/)."""

from __future__ import annotations

import ast
import dataclasses
import math
import sys
from pathlib import Path
from types import MappingProxyType

import pytest

from core.contracts import (
    AuctionStatus,
    AuctionType,
    Bid,
    EffectType,
    GameConfig,
    ITEM_CATALOG,
    ItemType,
    MarketProtocol,
    PublicAuctionState,
    dumps_contract,
)
from market import (
    Auctioneer,
    ItemEffectTracker,
    compute_dynamic_reserve_price,
    compute_idle_liquidity_tax,
    compute_inflation_multiplier,
    compute_turn_liquidity_taxes,
)


def _make_config(**overrides: object) -> GameConfig:
    return GameConfig(**overrides)


# =============================================================================
# Protocol & Isolation Tests
# =============================================================================


def test_auctioneer_implements_market_protocol() -> None:
    auctioneer = Auctioneer()
    assert isinstance(auctioneer, MarketProtocol)


def test_market_ast_import_isolation() -> None:
    """Verify all files in market/ only import stdlib, core.contracts, or market.*."""
    market_dir = Path(__file__).resolve().parent
    forbidden_roots = {"engine", "brain", "telemetry", "agents", "arena", "main"}
    allowed_non_stdlib = {"core", "market"}
    stdlib_names = sys.stdlib_module_names

    py_files = sorted(market_dir.glob("*.py"))
    assert py_files, "Expected Python modules in market/"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        is_test_file = py_file.name.startswith("test_")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, (
                        f"Forbidden import {alias.name!r} in {py_file.name}"
                    )
                    allowed = (
                        root in stdlib_names
                        or root in allowed_non_stdlib
                        or (is_test_file and root == "pytest")
                    )
                    assert allowed, (
                        f"Unapproved import {alias.name!r} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.module is None:
                    continue
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, (
                    f"Forbidden from-import {node.module!r} in {py_file.name}"
                )
                if root == "core":
                    assert node.module == "core.contracts", (
                        f"Only core.contracts may be imported from core, got {node.module!r}"
                    )
                allowed = (
                    root in stdlib_names
                    or root in allowed_non_stdlib
                    or (is_test_file and root == "pytest")
                )
                assert allowed, (
                    f"Unapproved from-import {node.module!r} in {py_file.name}"
                )


# =============================================================================
# Inflation & Dynamic Reserve Price Tests
# =============================================================================


def test_inflation_multiplier_scaling_and_floor() -> None:
    cfg = _make_config(baseline_money_supply=120.0, inflation_alpha=0.5)
    assert compute_inflation_multiplier(120.0, cfg) == pytest.approx(1.0)
    assert compute_inflation_multiplier(240.0, cfg) == pytest.approx(1.5)
    assert compute_inflation_multiplier(360.0, cfg) == pytest.approx(2.0)
    # Deflationary floor: 1.0 + 0.5 * (0/120 - 1) = 0.5
    assert compute_inflation_multiplier(0.0, cfg) == pytest.approx(0.5)

    steep_cfg = _make_config(baseline_money_supply=100.0, inflation_alpha=2.0)
    # 1.0 + 2.0 * (0 - 1) = -1.0 -> floored at 0.5
    assert compute_inflation_multiplier(0.0, steep_cfg) == pytest.approx(0.5)


def test_dynamic_reserve_price_scaling_rounding_and_minimum() -> None:
    cfg = _make_config(baseline_money_supply=120.0, inflation_alpha=0.5)
    base_sonar = ITEM_CATALOG[ItemType.SONAR_RADAR].base_price  # 22.0
    assert compute_dynamic_reserve_price(ItemType.SONAR_RADAR, 120.0, cfg) == 22.0
    # Supply 150 -> mult 1.125 -> 22.0 * 1.125 = 24.75
    assert compute_dynamic_reserve_price(ItemType.SONAR_RADAR, 150.0, cfg) == 24.75
    # Supply 137 -> mult 1 + 0.5*(17/120) = 1.0708333... -> 23.56
    expected = round(base_sonar * (1.0 + 0.5 * ((137.0 / 120.0) - 1.0)), 2)
    assert compute_dynamic_reserve_price(ItemType.SONAR_RADAR, 137.0, cfg) == expected

    # Minimum 1.0 floor even with tiny baseline/price edge
    low_cfg = _make_config(baseline_money_supply=1000.0, inflation_alpha=1.0)
    assert compute_dynamic_reserve_price(ItemType.SONAR_RADAR, 0.0, low_cfg) >= 1.0


def test_inflation_validation() -> None:
    cfg = _make_config()
    with pytest.raises(ValueError):
        compute_inflation_multiplier(-1.0, cfg)
    with pytest.raises(ValueError):
        compute_inflation_multiplier(math.nan, cfg)
    with pytest.raises(ValueError):
        compute_inflation_multiplier(math.inf, cfg)
    with pytest.raises(TypeError):
        compute_inflation_multiplier(True, cfg)  # type: ignore[arg-type]


# =============================================================================
# ItemEffectTracker Tests
# =============================================================================


def test_effect_tracker_all_five_items_and_grace_shield() -> None:
    tracker = ItemEffectTracker()
    # All 5 ItemTypes + GRACE_SHIELD
    tracker.activate(ItemType.POWER_PELLET, "p1", duration_turns=3)
    tracker.activate(ItemType.EXTRA_LIFE, "p1", duration_turns=0)
    tracker.activate(ItemType.SONAR_RADAR, "p1", duration_turns=2)
    tracker.activate(ItemType.GHOST_BRIBE, "p1", duration_turns=2)
    tracker.activate(
        ItemType.EMP_SABOTAGE, "p1", duration_turns=1, target_agent_id="p2"
    )
    tracker.activate(EffectType.GRACE_SHIELD, "p2", duration_turns=2)

    assert tracker.has_effect("p1", EffectType.POWER_PELLET)
    assert tracker.has_effect("p1", EffectType.SONAR_RADAR)
    assert tracker.has_effect("p1", EffectType.GHOST_BRIBE)
    assert not tracker.has_effect("p1", ItemType.EXTRA_LIFE)
    assert not tracker.has_effect("p1", EffectType.EMP_SABOTAGE)

    # EMP targeted p2, not p1
    assert tracker.has_effect("p2", EffectType.EMP_SABOTAGE)
    assert tracker.has_effect("p2", EffectType.GRACE_SHIELD)
    assert tracker.remaining_turns("p1", EffectType.POWER_PELLET) == 3
    assert tracker.remaining_turns("p2", EffectType.EMP_SABOTAGE) == 1

    # Tick 1: EMP on p2 expires
    expired_t1 = tracker.tick_decay()
    assert len(expired_t1) == 1
    assert expired_t1[0].effect_type is EffectType.EMP_SABOTAGE
    assert expired_t1[0].target_agent_id == "p2"
    assert not tracker.has_effect("p2", EffectType.EMP_SABOTAGE)
    assert tracker.remaining_turns("p1", EffectType.POWER_PELLET) == 2

    # Refresh POWER_PELLET on p1 back to 5 turns
    tracker.activate(EffectType.POWER_PELLET, "p1", duration_turns=5)
    assert tracker.remaining_turns("p1", EffectType.POWER_PELLET) == 5

    # Tick 2: SONAR_RADAR, GHOST_BRIBE on p1 and GRACE_SHIELD on p2 expire
    expired_t2 = tracker.tick_decay()
    expired_types = {(e.effect_type, e.target_agent_id or e.source_agent_id) for e in expired_t2}
    assert expired_types == {
        (EffectType.SONAR_RADAR, "p1"),
        (EffectType.GHOST_BRIBE, "p1"),
        (EffectType.GRACE_SHIELD, "p2"),
    }
    assert tracker.get_active_effects("p2") == ()
    assert len(tracker.get_active_effects("p1")) == 1
    assert tracker.remaining_turns("p1", EffectType.POWER_PELLET) == 4


# =============================================================================
# Vickrey Auction Tests
# =============================================================================


def test_vickrey_multi_bidder_second_price_and_update() -> None:
    cfg = _make_config(auction_interval=30, vickrey_window_ticks=1)
    auc = Auctioneer(cfg, seed=7)

    pub = auc.maybe_open_auction(turn=30, total_money_supply=120.0)
    assert pub is not None
    assert pub.auction_type is AuctionType.VICKREY
    assert pub.status is AuctionStatus.OPEN
    reserve = pub.reserve_price

    # Calling maybe_open_auction again while open returns existing state
    assert auc.maybe_open_auction(turn=30, total_money_supply=120.0) == pub

    # Submit bids; p1 updates its bid higher
    assert auc.submit_bid(Bid("p1", pub.auction_id, reserve + 5.0), agent_wallet=200.0)
    assert auc.submit_bid(Bid("p2", pub.auction_id, reserve + 20.0), agent_wallet=200.0)
    assert auc.submit_bid(Bid("p1", pub.auction_id, reserve + 35.0), agent_wallet=200.0)
    # Invalid replacement (exceeds wallet) must fail without overwriting p1's valid bid
    assert not auc.submit_bid(Bid("p1", pub.auction_id, 500.0), agent_wallet=200.0)
    # Wrong auction id rejected
    assert not auc.submit_bid(Bid("p3", "wrong_id", 100.0), agent_wallet=200.0)

    order_book, result = auc.step_auction(
        turn=30, agent_wallets={"p1": 200.0, "p2": 200.0}
    )
    assert order_book is not None and result is not None
    assert order_book.status is AuctionStatus.CLEARED
    assert result.winner_id == "p1"
    assert result.winning_bid == pytest.approx(reserve + 35.0)
    assert result.second_price == pytest.approx(reserve + 20.0)
    assert result.clearing_price == pytest.approx(reserve + 20.0)
    assert result.all_bids_count == 2
    assert auc.get_public_state() is None
    assert auc.get_history() == (result,)


def test_vickrey_single_bidder_pays_reserve_and_zero_below_reserve() -> None:
    cfg = _make_config(auction_interval=30, vickrey_window_ticks=1)
    auc = Auctioneer(cfg, seed=1)
    pub = auc.maybe_open_auction(turn=30, total_money_supply=120.0)
    assert pub is not None
    reserve = pub.reserve_price

    # 0-coin bid is accepted in submit_bid, but ineligible at resolution
    assert auc.submit_bid(Bid("p1", pub.auction_id, 0.0), agent_wallet=10.0)
    assert auc.submit_bid(Bid("p2", pub.auction_id, reserve + 40.0), agent_wallet=100.0)

    _, result = auc.step_auction(turn=30, agent_wallets={"p1": 10.0, "p2": 100.0})
    assert result is not None
    assert result.winner_id == "p2"
    # Only 1 eligible bid >= reserve -> pays reserve_price
    assert result.clearing_price == pytest.approx(reserve)
    assert result.second_price is None
    assert result.all_bids_count == 2


def test_vickrey_below_reserve_expires_unsold() -> None:
    cfg = _make_config(auction_interval=30, vickrey_window_ticks=1)
    auc = Auctioneer(cfg, seed=2)
    pub = auc.maybe_open_auction(turn=30, total_money_supply=120.0)
    assert pub is not None

    assert auc.submit_bid(Bid("p1", pub.auction_id, 0.0), agent_wallet=50.0)
    assert auc.submit_bid(
        Bid("p2", pub.auction_id, pub.reserve_price - 0.01), agent_wallet=50.0
    )

    order_book, result = auc.step_auction(
        turn=30, agent_wallets={"p1": 50.0, "p2": 50.0}
    )
    assert order_book is not None and result is not None
    assert order_book.status is AuctionStatus.EXPIRED
    assert result.winner_id is None
    assert result.clearing_price == 0.0
    assert result.winning_bid == 0.0


def test_vickrey_tie_breaking_deterministic_by_turn() -> None:
    cfg = _make_config(auction_interval=10, vickrey_window_ticks=1)
    tied_agents = ["agent_a", "agent_b", "agent_c"]

    # Turn 10 -> 10 % 3 == 1 -> agent_b
    auc1 = Auctioneer(cfg, seed=42)
    pub1 = auc1.maybe_open_auction(turn=10, total_money_supply=120.0)
    assert pub1 is not None
    for aid in reversed(tied_agents):
        assert auc1.submit_bid(
            Bid(aid, pub1.auction_id, pub1.reserve_price + 10.0), agent_wallet=100.0
        )
    _, res1 = auc1.step_auction(turn=10, agent_wallets={a: 100.0 for a in tied_agents})
    assert res1 is not None
    assert res1.winner_id == tied_agents[10 % 3]

    # Turn 20 -> 20 % 3 == 2 -> agent_c
    auc2 = Auctioneer(cfg, seed=42)
    pub2 = auc2.maybe_open_auction(turn=20, total_money_supply=120.0)
    assert pub2 is not None
    for aid in tied_agents:
        assert auc2.submit_bid(
            Bid(aid, pub2.auction_id, pub2.reserve_price + 10.0), agent_wallet=100.0
        )
    _, res2 = auc2.step_auction(turn=20, agent_wallets={a: 100.0 for a in tied_agents})
    assert res2 is not None
    assert res2.winner_id == tied_agents[20 % 3]


def test_vickrey_agent_death_and_insolvency_mid_auction() -> None:
    cfg = _make_config(auction_interval=30, vickrey_window_ticks=2)
    auc = Auctioneer(cfg, seed=5)
    pub = auc.maybe_open_auction(turn=30, total_money_supply=120.0)
    assert pub is not None
    reserve = pub.reserve_price

    assert auc.submit_bid(Bid("dead", pub.auction_id, reserve + 50.0), agent_wallet=200.0)
    assert auc.submit_bid(Bid("broke", pub.auction_id, reserve + 40.0), agent_wallet=200.0)
    assert auc.submit_bid(Bid("alive", pub.auction_id, reserve + 10.0), agent_wallet=200.0)

    # Tick 1 (turn 30): "dead" disappears from wallets, "broke" drops below bid
    ob1, res1 = auc.step_auction(
        turn=30,
        agent_wallets={"broke": reserve + 5.0, "alive": 200.0},
    )
    assert ob1 is not None and res1 is None
    assert ob1.status is AuctionStatus.OPEN
    assert [b.agent_id for b in ob1.bids] == ["alive"]

    # Tick 2 (turn 31): only "alive" remains -> wins at reserve price
    ob2, res2 = auc.step_auction(
        turn=31,
        agent_wallets={"broke": reserve + 5.0, "alive": 200.0},
    )
    assert ob2 is not None and res2 is not None
    assert ob2.status is AuctionStatus.CLEARED
    assert res2.winner_id == "alive"
    assert res2.clearing_price == pytest.approx(reserve)


# =============================================================================
# Dutch Auction Tests
# =============================================================================


def _open_second_auction_as_dutch(cfg: GameConfig, seed: int = 0) -> tuple[Auctioneer, float]:
    auc = Auctioneer(cfg, seed=seed)
    # 1st auction (turn 30) is Vickrey -> step to clear/expire
    auc.maybe_open_auction(turn=30, total_money_supply=120.0)
    auc.step_auction(turn=30, agent_wallets={"p1": 100.0})
    # 2nd auction (turn 60) must be Dutch
    pub = auc.maybe_open_auction(turn=60, total_money_supply=120.0)
    assert pub is not None
    assert pub.auction_type is AuctionType.DUTCH
    return auc, pub.reserve_price


def test_dutch_descending_clock_and_expiration() -> None:
    cfg = _make_config(
        auction_interval=30, vickrey_window_ticks=1, dutch_duration_ticks=5
    )
    auc, reserve = _open_second_auction_as_dutch(cfg, seed=3)
    pub = auc.get_public_state()
    assert pub is not None
    assert pub.current_price == pytest.approx(round(reserve * 2.0, 2))
    assert pub.ticks_remaining == 5

    prices = [pub.current_price]
    for offset in range(4):
        # Non-accepting bid must be rejected in Dutch
        assert not auc.submit_bid(
            Bid("p1", pub.auction_id, pub.current_price, accept_dutch=False),
            agent_wallet=500.0,
        )
        ob, res = auc.step_auction(turn=60 + offset, agent_wallets={"p1": 500.0})
        assert ob is not None and res is None
        assert ob.status is AuctionStatus.OPEN
        prices.append(ob.current_price)

    # Strictly descending to exact reserve_price on final tick
    assert prices == sorted(prices, reverse=True)
    assert len(set(prices)) == 5
    assert prices[-1] == pytest.approx(reserve)
    assert min(prices) >= reserve

    # 5th step with no claim expires unsold
    ob_final, res_final = auc.step_auction(turn=64, agent_wallets={"p1": 500.0})
    assert ob_final is not None and res_final is not None
    assert ob_final.status is AuctionStatus.EXPIRED
    assert res_final.winner_id is None
    assert res_final.clearing_price == 0.0
    assert auc.get_public_state() is None


def test_dutch_immediate_claim_and_tie_breaking() -> None:
    cfg = _make_config(
        auction_interval=30, vickrey_window_ticks=1, dutch_duration_ticks=5
    )
    auc, reserve = _open_second_auction_as_dutch(cfg, seed=9)
    pub = auc.get_public_state()
    assert pub is not None

    # Step once so price drops to step 2
    ob1, res1 = auc.step_auction(turn=60, agent_wallets={"a": 500.0, "b": 500.0})
    assert res1 is None and ob1 is not None
    tick2_price = ob1.current_price
    assert tick2_price < round(reserve * 2.0, 2)

    # Insufficient wallet rejected
    assert not auc.submit_bid(
        Bid("poor", pub.auction_id, tick2_price, accept_dutch=True),
        agent_wallet=tick2_price - 1.0,
    )

    # Simultaneous valid claims on turn 61 -> tie broken by sorted(tied)[61 % 2] = "b"
    assert auc.submit_bid(
        Bid("b", pub.auction_id, tick2_price, accept_dutch=True), agent_wallet=500.0
    )
    assert auc.submit_bid(
        Bid("a", pub.auction_id, tick2_price, accept_dutch=True), agent_wallet=500.0
    )

    ob2, res2 = auc.step_auction(turn=61, agent_wallets={"a": 500.0, "b": 500.0})
    assert ob2 is not None and res2 is not None
    assert ob2.status is AuctionStatus.CLEARED
    assert res2.winner_id == "b"
    assert res2.clearing_price == pytest.approx(tick2_price)
    assert auc.get_public_state() is None


# =============================================================================
# Periodic Schedule, Emergency Triggers, Cooldown, Item Selection & Reset
# =============================================================================


def test_periodic_30_turn_alternation_and_all_five_items() -> None:
    cfg = _make_config(
        auction_interval=30, vickrey_window_ticks=1, dutch_duration_ticks=3
    )
    auc = Auctioneer(cfg, seed=123)

    # Turn 0 and non-multiples of 30 do not open without emergency
    assert auc.maybe_open_auction(turn=0, total_money_supply=120.0) is None
    assert auc.maybe_open_auction(turn=15, total_money_supply=120.0) is None

    seen_items: set[ItemType] = set()
    seen_types: list[AuctionType] = []

    for i in range(6):
        turn = 30 * (i + 1)
        pub = auc.maybe_open_auction(turn=turn, total_money_supply=120.0)
        assert pub is not None
        seen_items.add(pub.item_type)
        seen_types.append(pub.auction_type)
        # Clear immediately so next periodic turn is free
        if pub.auction_type is AuctionType.VICKREY:
            auc.submit_bid(Bid("p1", pub.auction_id, pub.reserve_price), 500.0)
        else:
            auc.submit_bid(
                Bid("p1", pub.auction_id, pub.current_price, accept_dutch=True), 500.0
            )
        _, res = auc.step_auction(turn=turn, agent_wallets={"p1": 500.0})
        assert res is not None and res.winner_id == "p1"

    assert seen_types == [
        AuctionType.VICKREY,
        AuctionType.DUTCH,
        AuctionType.VICKREY,
        AuctionType.DUTCH,
        AuctionType.VICKREY,
        AuctionType.DUTCH,
    ]
    assert seen_items == set(ItemType)
    assert auc.get_average_market_price() > 0.0
    assert len(auc.get_history()) == 6


def test_emergency_trigger_cooldown_and_extra_life_bias() -> None:
    cfg = _make_config(
        auction_interval=30,
        vickrey_window_ticks=1,
        emergency_low_life_agents=2,
        emergency_cooldown_turns=8,
    )
    auc = Auctioneer(cfg, seed=11)

    # Below threshold -> no emergency
    assert auc.maybe_open_auction(turn=5, total_money_supply=120.0, low_life_count=1) is None

    # At threshold -> opens emergency auction
    em1 = auc.maybe_open_auction(turn=10, total_money_supply=120.0, low_life_count=2)
    assert em1 is not None
    auc.step_auction(turn=10, agent_wallets={"p1": 100.0})

    # Inside cooldown (turns 11..17) -> blocked
    for t in range(11, 18):
        assert (
            auc.maybe_open_auction(turn=t, total_money_supply=120.0, low_life_count=3)
            is None
        )

    # Outside cooldown (turn 18 == 10 + 8) -> allowed
    em2 = auc.maybe_open_auction(turn=18, total_money_supply=120.0, low_life_count=2)
    assert em2 is not None

    # Verify EXTRA_LIFE bias across many emergency triggers
    extra_life_count = 0
    trials = 40
    for idx in range(trials):
        trial_auc = Auctioneer(cfg, seed=idx)
        pub = trial_auc.maybe_open_auction(
            turn=5, total_money_supply=120.0, low_life_count=2
        )
        assert pub is not None
        if pub.item_type is ItemType.EXTRA_LIFE:
            extra_life_count += 1
    assert extra_life_count >= trials * 0.45


def test_determinism_and_reset() -> None:
    cfg = _make_config()
    a1 = Auctioneer(cfg, seed=99)
    a2 = Auctioneer(cfg, seed=99)

    pub1 = a1.maybe_open_auction(turn=30, total_money_supply=150.0)
    pub2 = a2.maybe_open_auction(turn=30, total_money_supply=150.0)
    assert pub1 == pub2
    assert pub1 is not None

    a1.submit_bid(Bid("p1", pub1.auction_id, 50.0), 100.0)
    _, res1 = a1.step_auction(turn=30, agent_wallets={"p1": 100.0})
    assert res1 is not None
    assert len(a1.get_history()) == 1

    # Reset restores exact initial state
    a1.reset(cfg, seed=99)
    assert a1.get_public_state() is None
    assert a1.get_history() == ()
    assert a1.maybe_open_auction(turn=30, total_money_supply=150.0) == pub2


def test_dutch_insolvency_filtered_and_rolling_avg_and_json_serializable() -> None:
    cfg = _make_config(
        auction_interval=30, vickrey_window_ticks=1, dutch_duration_ticks=3
    )
    auc = Auctioneer(cfg, seed=21)

    # First auction: Vickrey clears at 40.0
    p1 = auc.maybe_open_auction(turn=30, total_money_supply=120.0)
    assert p1 is not None
    assert "auction_id" in dumps_contract(p1)
    auc.submit_bid(Bid("a", p1.auction_id, 50.0), 100.0)
    auc.submit_bid(Bid("b", p1.auction_id, 40.0), 100.0)
    ob1, res1 = auc.step_auction(turn=30, agent_wallets={"a": 100.0, "b": 100.0})
    assert res1 is not None and ob1 is not None
    assert auc.get_average_market_price() == pytest.approx(max(40.0, p1.reserve_price))
    assert "clearing_price" in dumps_contract(res1)
    assert "bids" in dumps_contract(ob1)

    # Second auction: Dutch; agent submits claim, then loses coins before step_auction
    p2 = auc.maybe_open_auction(turn=60, total_money_supply=120.0)
    assert p2 is not None and p2.auction_type is AuctionType.DUTCH
    assert auc.submit_bid(
        Bid("a", p2.auction_id, p2.current_price, accept_dutch=True),
        agent_wallet=p2.current_price,
    )
    # Wallet dropped below current_price -> claim ignored, clock steps down
    ob2, res2 = auc.step_auction(turn=60, agent_wallets={"a": p2.current_price - 5.0})
    assert res2 is None and ob2 is not None
    assert ob2.status is AuctionStatus.OPEN

    # ActiveEffect JSON serialization check
    tracker = ItemEffectTracker()
    eff = tracker.activate(EffectType.POWER_PELLET, "a", 5)
    assert eff is not None
    assert "POWER_PELLET" in dumps_contract(eff)


def test_dutch_one_tick_and_zero_bid_rejection() -> None:
    cfg = _make_config(
        auction_interval=30, vickrey_window_ticks=1, dutch_duration_ticks=1
    )
    auc = Auctioneer(cfg, seed=5)
    # Open 1st (Vickrey) and let expire
    p1 = auc.maybe_open_auction(turn=30, total_money_supply=120.0)
    assert p1 is not None
    auc.step_auction(turn=30, agent_wallets={"a": 100.0})

    # Open 2nd (Dutch with 1-tick duration) -> must open directly at reserve_price
    p2 = auc.maybe_open_auction(turn=60, total_money_supply=120.0)
    assert p2 is not None and p2.auction_type is AuctionType.DUTCH
    assert p2.current_price == p2.reserve_price

    # 0-coin Dutch claim below current_price must be rejected
    assert not auc.submit_bid(
        Bid("a", p2.auction_id, 0.0, accept_dutch=True),
        agent_wallet=100.0,
    )
    # Exact reserve claim succeeds
    assert auc.submit_bid(
        Bid("a", p2.auction_id, p2.current_price, accept_dutch=True),
        agent_wallet=100.0,
    )
    ob, res = auc.step_auction(turn=60, agent_wallets={"a": 100.0})
    assert res is not None and res.winner_id == "a"
    assert res.clearing_price == p2.reserve_price


# =============================================================================
# v2.0 Idle-Liquidity Tax Tests
# =============================================================================


def test_idle_liquidity_tax_disabled_and_threshold() -> None:
    # v1.0 default liquidity_tax_rate == 0.0 -> always 0.0
    default_cfg = _make_config()
    assert default_cfg.liquidity_tax_rate == 0.0
    assert compute_idle_liquidity_tax(0.0, default_cfg) == 0.0
    assert compute_idle_liquidity_tax(500.0, default_cfg) == 0.0

    # Enabled tax: at or below threshold -> 0.0
    cfg = _make_config(
        liquidity_tax_threshold=80.0,
        liquidity_tax_rate=0.10,
        liquidity_tax_max_rate=0.25,
    )
    assert compute_idle_liquidity_tax(0.0, cfg) == 0.0
    assert compute_idle_liquidity_tax(79.99, cfg) == 0.0
    assert compute_idle_liquidity_tax(80.0, cfg) == 0.0


def test_idle_liquidity_tax_progressive_scaling_and_caps() -> None:
    cfg = _make_config(
        liquidity_tax_threshold=80.0,
        liquidity_tax_rate=0.10,
        liquidity_tax_max_rate=0.25,
    )
    # Excess = 20.0 -> effective_rate = 0.10 * (1 + 20/80) = 0.125 -> tax = 2.5
    assert compute_idle_liquidity_tax(100.0, cfg) == pytest.approx(2.5)
    # Excess = 80.0 -> effective_rate = 0.10 * (1 + 80/80) = 0.20 -> tax = 16.0
    assert compute_idle_liquidity_tax(160.0, cfg) == pytest.approx(16.0)
    # Excess = 200.0 -> progress factor capped at 1.5 -> 0.10 * 2.5 = 0.25 -> tax = 50.0
    assert compute_idle_liquidity_tax(280.0, cfg) == pytest.approx(50.0)

    # Capped by liquidity_tax_max_rate when base rate * (1 + 1.5) exceeds max_rate
    capped_cfg = _make_config(
        liquidity_tax_threshold=100.0,
        liquidity_tax_rate=0.20,
        liquidity_tax_max_rate=0.25,
    )
    # Excess = 200.0 -> uncapped rate = 0.20 * 2.5 = 0.50 -> capped at 0.25 -> tax = 50.0
    assert compute_idle_liquidity_tax(300.0, capped_cfg) == pytest.approx(50.0)

    # Capped at excess when round(..., 2) rounds above tiny excess
    tiny_excess_cfg = _make_config(
        liquidity_tax_threshold=10.0,
        liquidity_tax_rate=0.90,
        liquidity_tax_max_rate=0.90,
    )
    # Excess = 0.006 -> round(0.006 * 0.90, 2) = 0.01 > 0.006 -> clamped to 0.006
    assert compute_idle_liquidity_tax(10.006, tiny_excess_cfg) == pytest.approx(0.006)

    # Zero threshold uses max(1.0, 0.0) = 1.0 safely without division by zero
    zero_thresh_cfg = _make_config(
        liquidity_tax_threshold=0.0,
        liquidity_tax_rate=0.10,
        liquidity_tax_max_rate=0.25,
    )
    # Excess = 10.0 -> rate = min(0.25, 0.10 * (1 + 1.5)) = 0.25 -> tax = 2.5
    assert compute_idle_liquidity_tax(10.0, zero_thresh_cfg) == pytest.approx(2.5)


def test_idle_liquidity_tax_validation() -> None:
    cfg = _make_config(liquidity_tax_rate=0.10)
    with pytest.raises(ValueError):
        compute_idle_liquidity_tax(-0.01, cfg)
    with pytest.raises(ValueError):
        compute_idle_liquidity_tax(math.nan, cfg)
    with pytest.raises(ValueError):
        compute_idle_liquidity_tax(math.inf, cfg)
    with pytest.raises(ValueError):
        compute_idle_liquidity_tax(-math.inf, cfg)
    with pytest.raises(TypeError):
        compute_idle_liquidity_tax(True, cfg)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_idle_liquidity_tax("100", cfg)  # type: ignore[arg-type]


def test_turn_liquidity_taxes_intervals_and_validation() -> None:
    cfg = _make_config(
        liquidity_tax_threshold=80.0,
        liquidity_tax_rate=0.10,
        liquidity_tax_max_rate=0.25,
        liquidity_tax_interval=10,
    )
    wallets = {"p1": 50.0, "p2": 80.0, "p3": 100.0, "p4": 160.0}

    # Turn 0 and non-interval turns return empty dict
    assert compute_turn_liquidity_taxes(0, wallets, cfg) == {}
    assert compute_turn_liquidity_taxes(1, wallets, cfg) == {}
    assert compute_turn_liquidity_taxes(9, wallets, cfg) == {}

    # v1.0 default rate=0.0 returns empty dict even on interval turn
    assert compute_turn_liquidity_taxes(10, wallets, _make_config()) == {}

    # Interval turn fires and omits agents with zero tax
    taxes = compute_turn_liquidity_taxes(10, wallets, cfg)
    assert taxes == {"p3": pytest.approx(2.5), "p4": pytest.approx(16.0)}
    assert "p1" not in taxes
    assert "p2" not in taxes

    # liquidity_tax_interval == 0 falls back to max(1, 0) == 1 (fires every turn > 0)
    every_turn_cfg = _make_config(
        liquidity_tax_threshold=80.0,
        liquidity_tax_rate=0.10,
        liquidity_tax_max_rate=0.25,
        liquidity_tax_interval=0,
    )
    assert compute_turn_liquidity_taxes(0, wallets, every_turn_cfg) == {}
    assert compute_turn_liquidity_taxes(3, wallets, every_turn_cfg) == {
        "p3": pytest.approx(2.5),
        "p4": pytest.approx(16.0),
    }

    # Turn validation
    with pytest.raises(TypeError):
        compute_turn_liquidity_taxes(True, wallets, cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_turn_liquidity_taxes(-1, wallets, cfg)

    # Invalid wallet on active tax turn raises
    with pytest.raises(ValueError):
        compute_turn_liquidity_taxes(10, {"p1": math.nan}, cfg)
    with pytest.raises(ValueError):
        compute_turn_liquidity_taxes(10, {"p1": -5.0}, cfg)
    with pytest.raises(TypeError):
        compute_turn_liquidity_taxes(10, {"p1": False}, cfg)  # type: ignore[dict-item]


def test_auctioneer_compute_liquidity_taxes_privacy_and_proxy() -> None:
    cfg = _make_config(
        auction_interval=30,
        liquidity_tax_threshold=80.0,
        liquidity_tax_rate=0.10,
        liquidity_tax_max_rate=0.25,
        liquidity_tax_interval=10,
    )
    auc = Auctioneer(cfg, seed=13)
    assert isinstance(auc, MarketProtocol)

    wallets = {"p1": 60.0, "p2": 100.0, "p3": 280.0}

    # Turn 0 -> empty MappingProxyType
    t0 = auc.compute_liquidity_taxes(0, wallets)
    assert isinstance(t0, MappingProxyType)
    assert dict(t0) == {}

    # Turn 10 -> immutable MappingProxyType with expected taxes
    t10 = auc.compute_liquidity_taxes(10, wallets)
    assert isinstance(t10, MappingProxyType)
    assert dict(t10) == {"p2": pytest.approx(2.5), "p3": pytest.approx(50.0)}
    with pytest.raises(TypeError):
        t10["p2"] = 0.0  # type: ignore[index]

    # Public state must never leak rival wallets or private tax data
    assert auc.get_public_state() is None
    pub = auc.maybe_open_auction(turn=30, total_money_supply=440.0)
    assert pub is not None
    assert isinstance(pub, PublicAuctionState)
    t30 = auc.compute_liquidity_taxes(30, wallets)
    assert dict(t30) == {"p2": pytest.approx(2.5), "p3": pytest.approx(50.0)}

    pub_after = auc.get_public_state()
    assert pub_after == pub
    pub_fields = {f.name for f in dataclasses.fields(PublicAuctionState)}
    assert pub_fields.isdisjoint({"wallets", "agent_wallets", "taxes", "liquidity_tax"})
    pub_json = dumps_contract(pub_after)
    assert "p2" not in pub_json
    assert "p3" not in pub_json

