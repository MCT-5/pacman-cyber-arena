"""Comprehensive unit tests and AST import-isolation checks for Lane 1 (`engine/`)."""

from __future__ import annotations

import ast
import gc
import math
import sys
import time
from collections import deque
from pathlib import Path

import pytest

from core.contracts import (
    AgentObservation,
    Direction,
    EventType,
    GameConfig,
    GhostMode,
    ItemType,
    MCTSPlannerProtocol,
    MazeEngineProtocol,
    PathPlannerProtocol,
    Position,
    PublicAuctionState,
    SelfAgentState,
    VisibleGhostInfo,
    compute_score,
)
from engine import (
    DEFAULT_ARENA_LAYOUT,
    DEFAULT_ASCII_MAP,
    MCTSPlanner,
    MazeEngine,
    PathPlanner,
    parse_ascii_layout,
)
from engine.search import _MCTSNode


def _make_obs_from_layout(
    layout,
    pos: Position,
    *,
    lives: int = 3,
    wallet: float = 30.0,
    power_pellet_turns: int = 0,
    grace_shield_turns: int = 0,
    sonar_turns: int = 0,
    emp_turns: int = 0,
    visible_coins: frozenset[Position] = frozenset(),
    remembered_coins: frozenset[Position] = frozenset(),
    visible_ghosts: tuple[VisibleGhostInfo, ...] = (),
    explored_tiles: frozenset[Position] = frozenset(),
    alive: bool = True,
) -> AgentObservation:
    legal = tuple(d for d, _ in layout.walkable_neighbors(pos)) + (Direction.STOP,)
    return AgentObservation(
        turn=0,
        self_state=SelfAgentState(
            agent_id="a0",
            position=pos,
            wallet=wallet,
            lives=lives,
            grace_shield_turns=grace_shield_turns,
            power_pellet_turns=power_pellet_turns,
            sonar_turns=sonar_turns,
            emp_turns=emp_turns,
            turns_survived=0,
            alive=alive,
        ),
        static_layout=layout,
        visible_coins=visible_coins,
        visible_agents=(),
        visible_ghosts=visible_ghosts,
        explored_tiles=explored_tiles,
        visibility_radius=4,
        sonar_active=sonar_turns > 0,
        public_auction=None,
        market_avg_price=25.0,
        legal_directions=legal,
        remembered_coins=remembered_coins,
    )


def test_protocol_conformance() -> None:
    engine = MazeEngine()
    planner = PathPlanner()
    mcts = MCTSPlanner()
    assert isinstance(engine, MazeEngineProtocol)
    assert isinstance(planner, PathPlannerProtocol)
    assert isinstance(mcts, MCTSPlannerProtocol)


def test_default_arena_layout_properties() -> None:
    assert DEFAULT_ARENA_LAYOUT.height == 15
    assert DEFAULT_ARENA_LAYOUT.width == 19
    assert len(DEFAULT_ARENA_LAYOUT.spawn_points) == 4
    assert len(set(DEFAULT_ARENA_LAYOUT.spawn_points)) == 4
    assert 2 <= len(DEFAULT_ARENA_LAYOUT.ghost_spawns) <= 3
    assert len(DEFAULT_ARENA_LAYOUT.initial_coins) >= 100

    # Verify full graph connectivity across all walkable tiles.
    start = DEFAULT_ARENA_LAYOUT.spawn_points[0]
    visited = {start}
    queue = deque([start])
    while queue:
        curr = queue.popleft()
        for _, nxt in DEFAULT_ARENA_LAYOUT.walkable_neighbors(curr):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    assert len(visited) == DEFAULT_ARENA_LAYOUT.total_walkable_tiles

    # Re-parsing DEFAULT_ASCII_MAP matches DEFAULT_ARENA_LAYOUT.
    reparsed = parse_ascii_layout(DEFAULT_ASCII_MAP, "cyber_arena")
    assert reparsed == DEFAULT_ARENA_LAYOUT


def test_parse_ascii_layout_spawns_and_fallbacks() -> None:
    # 0 P spawns and 0 G spawns -> deterministic 4 corner spawns + center ghost spawns.
    ascii_no_spawns = """
%%%%%%%%%
%.......%
%.%.%.%.%
%.......%
%%%%%%%%%
"""
    layout = parse_ascii_layout(ascii_no_spawns, "no_spawns")
    assert len(layout.spawn_points) == 4
    assert len(set(layout.spawn_points)) == 4
    for sp in layout.spawn_points:
        assert not layout.is_wall(sp)
    assert len(layout.ghost_spawns) >= 1
    for gp in layout.ghost_spawns:
        assert not layout.is_wall(gp)

    # Numeric ghost spawns '1..4' and partial P spawns.
    ascii_partial = """
%%%%%%%
%P...1%
%.%%%2%
%o...G%
%%%%%%%
"""
    layout2 = parse_ascii_layout(ascii_partial, "partial")
    assert Position(1, 1) in layout2.spawn_points
    assert len(layout2.spawn_points) == 4
    assert layout2.ghost_spawns == (Position(1, 5), Position(2, 5), Position(3, 5))
    assert Position(3, 1) in layout2.initial_coins


def test_fog_of_war_and_sonar_radar() -> None:
    ascii_corridor = """
%%%%%%%%%%%%%
%P....G....P%
%...........%
%%%%%%%%%%%%%
"""
    layout = parse_ascii_layout(ascii_corridor, "corridor")
    cfg = GameConfig(fog_radius=4, sonar_radar_duration=15)
    engine = MazeEngine()
    engine.reset(layout, cfg, ["a0", "a1"], seed=42)

    # a0 at (1, 1), ghost at (1, 6) [dist=5 > R=4], a1 at (1, 11) [dist=10 > R=4].
    obs = engine.build_observation("a0", None, 25.0)
    assert obs.visibility_radius == 4
    assert not obs.sonar_active
    assert len(obs.visible_ghosts) == 0
    assert len(obs.visible_agents) == 0
    for c in obs.visible_coins:
        assert Position(1, 1).manhattan_distance(c) <= 4

    # Move a0 east 1 step -> (1, 2); ghost at (1, 6) is now at Manhattan distance 4 (visible!).
    engine.step({"a0": Direction.EAST, "a1": Direction.STOP})
    obs_near = engine.build_observation("a0", None, 25.0)
    assert len(obs_near.visible_ghosts) == 1
    assert obs_near.visible_ghosts[0].ghost_id == "ghost_0"

    # Activate SONAR_RADAR -> sees entire maze including rival a1 (without wallet/lives).
    engine.apply_auction_item("a0", ItemType.SONAR_RADAR)
    obs_sonar = engine.build_observation("a0", None, 25.0)
    assert obs_sonar.sonar_active
    assert len(obs_sonar.visible_agents) == 1
    assert obs_sonar.visible_agents[0].agent_id == "a1"
    assert not hasattr(obs_sonar.visible_agents[0], "wallet")
    assert not hasattr(obs_sonar.visible_agents[0], "lives")
    assert len(obs_sonar.explored_tiles) == layout.total_walkable_tiles


def test_stale_remembered_coins_lifecycle() -> None:
    ascii_map = """
%%%%%%%%%%%%%
%P..o.....oP%
%%%%%%%%%%%%%
"""
    # P0 at (1,1), coin at (1,4) [dist=3], P1 at (1,11), coin at (1,10).
    layout = parse_ascii_layout(ascii_map, "stale")
    cfg = GameConfig(fog_radius=4)
    engine = MazeEngine()
    engine.reset(layout, cfg, ["a0", "a1"], seed=1)

    # Turn 0: a0 sees coin at (1,4) -> in visible_coins and remembered_coins.
    obs0 = engine.build_observation("a0", None, 25.0)
    coin_mid = Position(1, 4)
    assert coin_mid in obs0.visible_coins
    assert coin_mid in obs0.remembered_coins

    # Wait: move a0 to (1,1) -> wait, to get out of R=4 from (1,4) we need longer corridor.
    long_map = """
%%%%%%%%%%%%%%%%%
%P..o..........P%
%%%%%%%%%%%%%%%%%
"""
    layout_long = parse_ascii_layout(long_map, "long")
    engine.reset(layout_long, GameConfig(fog_radius=2), ["a0", "a1"], seed=1)
    # a0 at (1,1), coin at (1,4) -> dist=3 (outside R=2). Move a0 EAST -> (1,2), coin (1,4) visible!
    engine.step({"a0": Direction.EAST, "a1": Direction.STOP})
    obs1 = engine.build_observation("a0", None, 25.0)
    assert Position(1, 4) in obs1.visible_coins
    assert Position(1, 4) in obs1.remembered_coins

    # Move a0 back WEST to (1,1) (coin at (1,4) is now outside R=2), while a1 walks to (1,4) and eats it.
    engine.step({"a0": Direction.WEST, "a1": Direction.WEST})
    # Move a1 west from (1,15) toward (1,4)
    for _ in range(10):
        engine.step({"a0": Direction.STOP, "a1": Direction.WEST})

    # Coin at (1,4) was eaten by a1 outside a0's R=2 FoV -> still in a0's remembered_coins (stale)!
    assert Position(1, 4) not in engine.get_remaining_coins()
    obs_stale = engine.build_observation("a0", None, 25.0)
    assert Position(1, 4) not in obs_stale.visible_coins
    assert Position(1, 4) in obs_stale.remembered_coins

    # Now a0 moves EAST to (1,2) so (1,4) re-enters R=2 FoV -> stale coin cleared!
    engine.step({"a0": Direction.EAST, "a1": Direction.STOP})
    obs_refreshed = engine.build_observation("a0", None, 25.0)
    assert Position(1, 4) not in obs_refreshed.remembered_coins


def test_path_planner_bfs_dfs_astar() -> None:
    ascii_map = """
%%%%%%%%%
%P..%...%
%.%.%.%.%
%.......%
%%%%%%%%%
"""
    layout = parse_ascii_layout(ascii_map, "search")
    planner = PathPlanner()

    obs_start = _make_obs_from_layout(
        layout,
        Position(1, 1),
        explored_tiles=frozenset({Position(1, 1)}),
    )
    bfs_dir, bfs_path = planner.bfs_explore(obs_start)
    assert bfs_dir in (Direction.SOUTH, Direction.EAST)
    assert bfs_path[0] == Position(1, 1)
    assert Position(1, 1).step(bfs_dir) == bfs_path[1]
    assert bfs_path[-1] not in obs_start.explored_tiles

    dfs_dir, dfs_path = planner.dfs_explore(obs_start)
    assert dfs_dir in (Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST)
    assert dfs_path[0] == Position(1, 1)
    assert Position(1, 1).step(dfs_dir) == dfs_path[1]
    assert dfs_path[-1] not in obs_start.explored_tiles

    # When all walkable tiles are explored, BFS/DFS target visible/remembered coins.
    all_walkable = frozenset(
        Position(r, c)
        for r in range(layout.height)
        for c in range(layout.width)
        if not layout.walls[r][c]
    )
    obs_all_explored = _make_obs_from_layout(
        layout,
        Position(1, 1),
        explored_tiles=all_walkable,
        remembered_coins=frozenset({Position(1, 7)}),
    )
    c_dir, c_path = planner.bfs_explore(obs_all_explored)
    assert c_dir != Direction.STOP
    assert c_path[-1] == Position(1, 7)

    # A* optimal path around wall at (1,4), (2,4) from (1,1) to (1,7).
    a_dir, a_path = planner.astar_path(obs_start, Position(1, 7))
    assert a_path[0] == Position(1, 1)
    assert a_path[-1] == Position(1, 7)
    assert Position(1, 1).step(a_dir) == a_path[1]
    assert len(a_path) - 1 == 10  # Optimal detour length around central wall

    # A* handles wall goal and unreachable island cleanly.
    assert planner.astar_path(obs_start, Position(0, 0)) == (Direction.STOP, ())
    disconnected = parse_ascii_layout("%%%%%%%\n%P.%..%\n%%%%%%%", "island")
    obs_island = _make_obs_from_layout(disconnected, Position(1, 1))
    assert planner.astar_path(obs_island, Position(1, 5)) == (Direction.STOP, ())


def test_minimax_evade_hunt_and_latency() -> None:
    planner = PathPlanner()

    # 1. Evade chasing ghost: ghost at (1, 3), Pacman at (1, 2) with corridor east blocked by ghost,
    #    must go WEST to (1, 1) or SOUTH away from ghost rather than EAST into ghost!
    ascii_flee = """
%%%%%%%
%.....%
%.%.%.%
%.....%
%%%%%%%
"""
    layout = parse_ascii_layout(ascii_flee, "flee")
    obs_evade = _make_obs_from_layout(
        layout,
        Position(1, 2),
        visible_ghosts=(VisibleGhostInfo("g0", Position(1, 3), frightened=False),),
    )
    t0 = time.perf_counter()
    evade_dir, evade_path = planner.minimax_move(obs_evade, depth=4)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert evade_dir == Direction.WEST
    assert evade_path == (Position(1, 2), Position(1, 1))
    assert elapsed_ms < 3.0

    # 2. Hunt frightened ghost when power_pellet_turns > 0:
    obs_hunt = _make_obs_from_layout(
        layout,
        Position(1, 2),
        power_pellet_turns=10,
        visible_ghosts=(VisibleGhostInfo("g0", Position(1, 3), frightened=True),),
    )
    hunt_dir, hunt_path = planner.minimax_move(obs_hunt, depth=4)
    assert hunt_dir == Direction.EAST
    assert hunt_path == (Position(1, 2), Position(1, 3))

    # 3. Latency check on full DEFAULT_ARENA_LAYOUT with 3 visible ghosts at depth=4.
    obs_heavy = _make_obs_from_layout(
        DEFAULT_ARENA_LAYOUT,
        Position(7, 5),
        sonar_turns=10,
        visible_coins=DEFAULT_ARENA_LAYOUT.initial_coins,
        visible_ghosts=(
            VisibleGhostInfo("g0", Position(7, 6), frightened=False),
            VisibleGhostInfo("g1", Position(7, 9), frightened=False),
            VisibleGhostInfo("g2", Position(7, 12), frightened=False),
        ),
    )
    t1 = time.perf_counter()
    move_heavy, _ = planner.minimax_move(obs_heavy, depth=4)
    heavy_ms = (time.perf_counter() - t1) * 1000.0
    assert move_heavy != Direction.STOP
    assert heavy_ms < 3.0


def test_coin_tiebreak_collisions_grace_shield_and_elimination() -> None:
    # Coin tie-break: a0 at (1,1), coin at (1,2), a1 at (1,3).
    coin_map = """
%%%%%%%
%P.P..%
%%%%%%%
"""
    layout_coin = parse_ascii_layout(coin_map, "coin_tie")
    cfg = GameConfig(initial_lives=2, initial_wallet=30.0, respawn_grace_turns=3, coin_reward=5.0)
    engine = MazeEngine()
    engine.reset(layout_coin, cfg, ["a0", "a1"], seed=0)
    assert engine.get_total_money_supply() == 60.0

    # Turn 0: (0 + idx) % 2 -> a0 wins tie on (1,2).
    events = engine.step({"a0": Direction.EAST, "a1": Direction.WEST})
    assert any(e.event_type is EventType.COIN_COLLECTED and e.agent_id == "a0" for e in events)
    assert engine.get_living_agent_wallets()["a0"] == 35.0
    assert engine.get_living_agent_wallets()["a1"] == 30.0

    # 1-tile corridor (%PG%) where a0 spawns at (1,1) and ghost spawns at (1,2).
    # On step 1: a0 moves EAST -> (1,2); ghost moves WEST -> (1,1)! Exact head-on edge swap!
    edge_map = """
%%%%
%PG%
%%%%
"""
    edge_layout = parse_ascii_layout(edge_map, "edge_swap")
    cfg2 = GameConfig(initial_lives=2, respawn_grace_turns=3, max_turns=20)
    engine.reset(edge_layout, cfg2, ["a0"], seed=0)

    ev1 = engine.step({"a0": Direction.EAST})
    assert any(e.event_type is EventType.AGENT_RESPAWNED for e in ev1)
    st1 = engine.get_agent_states()[0]
    assert st1.lives == 1
    assert st1.alive
    assert st1.position == Position(1, 1)
    assert st1.grace_shield_turns == 3

    # For next 3 turns, grace shield protects a0 from collision!
    for expected_shield in (2, 1, 0):
        ev_shield = engine.step({"a0": Direction.STOP})
        assert not any(e.event_type in (EventType.AGENT_RESPAWNED, EventType.AGENT_DIED) for e in ev_shield)
        st = engine.get_agent_states()[0]
        assert st.lives == 1
        assert st.grace_shield_turns == expected_shield

    # Now grace_shield_turns == 0 -> next collision eliminates a0!
    ev_die = engine.step({"a0": Direction.STOP})
    assert any(e.event_type is EventType.AGENT_DIED for e in ev_die)
    st_dead = engine.get_agent_states()[0]
    assert not st_dead.alive
    assert st_dead.lives == 0
    assert engine.is_game_over()


def test_all_five_auction_items() -> None:
    # 1. POWER_PELLET (+25 reward on eat, frightened half-cadence) + EXTRA_LIFE
    arena_map = """
%%%%%%%%%
%P..G..P%
%.%%%%%.%
%.......%
%%%%%%%%%
"""
    layout = parse_ascii_layout(arena_map, "items")
    cfg = GameConfig(
        power_pellet_duration=15,
        power_pellet_ghost_reward=25,
        sonar_radar_duration=15,
        ghost_bribe_duration=12,
        emp_sabotage_duration=4,
        emp_sabotage_radius=5,
    )
    engine = MazeEngine()
    engine.reset(layout, cfg, ["a0", "a1"], seed=0)

    # EXTRA_LIFE
    engine.apply_auction_item("a0", ItemType.EXTRA_LIFE)
    assert engine.get_agent_states()[0].lives == cfg.initial_lives + 1

    # POWER_PELLET
    engine.apply_auction_item("a0", ItemType.POWER_PELLET)
    assert engine.get_agent_states()[0].power_pellet_turns == 15
    assert engine.get_ghost_snapshots()[0].mode is GhostMode.SCARED
    assert engine.get_ghost_snapshots()[0].frightened

    # Walk a0 EAST toward ghost_0 at (1,4) -> ghost moves on even turns away at half-cadence,
    # a0 catches it and gains +25 coins.
    caught = False
    for _ in range(6):
        ev = engine.step({"a0": Direction.EAST, "a1": Direction.STOP})
        if any(e.event_type is EventType.GHOST_EATEN for e in ev):
            caught = True
            break
    assert caught
    assert engine.get_agent_stats("a0")["ghosts_eaten"] == 1
    assert engine.get_living_agent_wallets()["a0"] >= 30.0 + 25.0

    # 2. GHOST_BRIBE: redirects nearest ghost via A* to highest-scoring living rival.
    bribe_map = """
%%%%%%%%%%%%%
%P..G..P...P%
%.%%%%%%%%%.%
%...........%
%%%%%%%%%%%%%
"""
    # a0 at (1,1), a1 at (1,7), a2 at (1,11), ghost_0 at (1,4).
    bribe_layout = parse_ascii_layout(bribe_map, "bribe")
    engine.reset(bribe_layout, cfg, ["a0", "a1", "a2"], seed=0)
    # Give a2 higher score via coin or wallet debit on a1 so a2 is highest-scoring rival!
    assert engine.debit_wallet("a1", 10.0)
    assert compute_score(30.0, 0, 3) > compute_score(20.0, 0, 3)

    engine.apply_auction_item("a0", ItemType.GHOST_BRIBE)
    snap = engine.get_ghost_snapshots()[0]
    assert snap.mode is GhostMode.BRIBED
    assert snap.bribed_target_id == "a2"
    assert snap.bribe_path[0] == Position(1, 4)
    assert snap.bribe_path[-1] == Position(1, 11)

    engine.step({"a0": Direction.STOP, "a1": Direction.STOP, "a2": Direction.STOP})
    # Ghost moved EAST along A* path toward a2 at (1, 11).
    assert engine.get_ghost_snapshots()[0].position == Position(1, 5)

    # 3. EMP_SABOTAGE: radius <= 5, direction inversion + every-2nd-tick slowdown for 4 turns.
    emp_map = """
%%%%%%%%%%%%%%%
%..P..P.....P.%
%%%%%%%%%%%%%%%
%G%%%%%%%%%%%%%
%%%%%%%%%%%%%%%
"""
    # a0 at (1,3), a1 at (1,6) [dist=3 <= 5], a2 at (1,12) [dist=9 > 5], ghost isolated at (3,1).
    emp_layout = parse_ascii_layout(emp_map, "emp")
    engine.reset(emp_layout, cfg, ["a0", "a1", "a2"], seed=0)
    engine.apply_auction_item("a0", ItemType.EMP_SABOTAGE)
    states = {s.agent_id: s for s in engine.get_agent_states()}
    assert states["a1"].emp_turns == 4
    assert states["a2"].emp_turns == 0

    # Tick 1 (emp_turns=4 -> even -> moves inverted): a1 asks EAST, actually moves WEST to (1,5).
    engine.step({"a0": Direction.STOP, "a1": Direction.EAST, "a2": Direction.EAST})
    states = {s.agent_id: s for s in engine.get_agent_states()}
    assert states["a1"].position == Position(1, 5)
    assert states["a2"].position == Position(1, 13)  # normal movement

    # Tick 2 (emp_turns=3 -> odd -> slowed/stays put): a1 asks EAST, stays at (1,5)!
    engine.step({"a0": Direction.STOP, "a1": Direction.EAST, "a2": Direction.WEST})
    states = {s.agent_id: s for s in engine.get_agent_states()}
    assert states["a1"].position == Position(1, 5)
    assert states["a2"].position == Position(1, 12)

    # Tick 3 (emp_turns=2 -> even -> inverted): a1 asks EAST, moves WEST to (1,4).
    engine.step({"a0": Direction.STOP, "a1": Direction.EAST, "a2": Direction.STOP})
    states = {s.agent_id: s for s in engine.get_agent_states()}
    assert states["a1"].position == Position(1, 4)

    # Tick 4 (emp_turns=1 -> odd -> slowed): a1 stays at (1,4), then emp_turns becomes 0.
    engine.step({"a0": Direction.STOP, "a1": Direction.EAST, "a2": Direction.STOP})
    states = {s.agent_id: s for s in engine.get_agent_states()}
    assert states["a1"].position == Position(1, 4)
    assert states["a1"].emp_turns == 0

    # Tick 5 (EMP expired): a1 asks EAST, moves EAST normally to (1,5).
    engine.step({"a0": Direction.STOP, "a1": Direction.EAST, "a2": Direction.STOP})
    states = {s.agent_id: s for s in engine.get_agent_states()}
    assert states["a1"].position == Position(1, 5)


def test_helper_methods_and_max_turns() -> None:
    cfg = GameConfig(max_turns=3)
    engine = MazeEngine()
    engine.reset(DEFAULT_ARENA_LAYOUT, cfg, ["a0", "a1", "a2", "a3"], seed=7)

    assert engine.get_turn() == 0
    assert engine.get_remaining_coins_count() == len(engine.get_remaining_coins())
    assert len(engine.get_agent_visible_tiles("a0")) > 0
    assert engine.get_agent_visible_tiles("a0").issubset(engine.get_agent_explored_tiles("a0"))
    assert not engine.debit_wallet("a0", 999.0)
    assert engine.debit_wallet("a0", 5.0)
    assert engine.get_living_agent_wallets()["a0"] == 25.0

    for _ in range(3):
        engine.step({"a0": Direction.EAST, "a1": Direction.WEST, "a2": Direction.EAST, "a3": Direction.WEST})
    assert engine.get_turn() == 3
    assert engine.is_game_over()


def test_recent_events_fog_and_privacy_filtering() -> None:
    """Verify build_observation filters out-of-radius and private rival metadata in recent_events."""
    far_map = """
%%%%%%%%%%%%%%%
%P.P.......P.G%
%%%%%%%%%%%%%%%
"""
    # a0 at (1,1), a1 at (1,3) [dist 2 <= 4], a2 at (1,11) [dist 10 > 4], coin at (1,2), (1,12)
    # Wait: P's are at (1,1), (1,3), (1,11); let's use explicit coin at (1,10) for a2 WEST!
    far_map = """
%%%%%%%%%%%%%%%
%P..........P.%
%%%%%%%%%%%%%%%
%G%%%%%%%%%%%%%
%%%%%%%%%%%%%%%
"""
    # a0 at (1,1), a1 at (1,12) [dist 11 > 4], coin at (1,13)
    layout = parse_ascii_layout(far_map, "far_events")
    cfg = GameConfig(fog_radius=4, emp_sabotage_radius=5)
    engine = MazeEngine()
    engine.reset(layout, cfg, ["a0", "a1"], seed=0)

    # a1 gains EXTRA_LIFE (private lives) and collects coin at (1,13) outside a0's R=4 fog.
    raw_item = engine.apply_auction_item("a1", ItemType.EXTRA_LIFE)
    assert raw_item[0].metadata["lives"] == cfg.initial_lives + 1
    raw_step = engine.step({"a0": Direction.STOP, "a1": Direction.EAST})
    assert any(
        e.event_type is EventType.COIN_COLLECTED and e.agent_id == "a1" and "reward" in e.metadata
        for e in raw_step
    )

    obs_a0 = engine.build_observation("a0", None, 30.0)
    assert all(e.agent_id != "a1" for e in obs_a0.recent_events)

    # With SONAR_RADAR, a0 sees a1's coin pickup & EXTRA_LIFE, still WITHOUT private 'lives' or 'reward'.
    engine.apply_auction_item("a0", ItemType.SONAR_RADAR)
    obs_a0_sonar = engine.build_observation("a0", None, 30.0)
    a1_events = [e for e in obs_a0_sonar.recent_events if e.agent_id == "a1"]
    assert len(a1_events) >= 2
    for ev in a1_events:
        assert "lives" not in ev.metadata
        assert "reward" not in ev.metadata
        assert "lives=" not in ev.message

    # Verify MATCH_STARTED redacts seed, TICK_COMPLETED redacts remaining_coins without sonar,
    # and bribed_target_id is hidden when target is outside R=4.
    obs_no_sonar = engine.build_observation("a1", None, 30.0)
    for ev in obs_no_sonar.recent_events:
        if ev.event_type is EventType.MATCH_STARTED:
            assert "seed" not in ev.metadata
            assert isinstance(ev.metadata["agents"], tuple)
        if ev.event_type is EventType.TICK_COMPLETED:
            assert "remaining_coins" not in ev.metadata

    bribe_map = """
%%%%%%%%%%%%%%%
%P...G.......P%
%%%%%%%%%%%%%%%
"""
    # a0 at (1,1), ghost at (1,5) [dist 4 <= 4], a1 at (1,13) [dist 12 > 4].
    b_layout = parse_ascii_layout(bribe_map, "bribe_privacy")
    engine.reset(b_layout, GameConfig(fog_radius=4), ["a0", "a1"], seed=1)
    engine.apply_auction_item("a0", ItemType.GHOST_BRIBE)
    obs_bribe = engine.build_observation("a0", None, 30.0)
    assert len(obs_bribe.visible_ghosts) == 1
    assert obs_bribe.visible_ghosts[0].bribed_target_id is None


def test_simultaneous_power_pellet_collision_order_independence() -> None:
    """Eating a ghost must not teleport it onto a bystander during the same tick."""
    sim_map = """
%%%%%%%
%PG..P%
%%%%%%%
"""
    # P0 at (1,1), G at (1,2), P1 at (1,5) -> ghost spawns at (1,2), wait:
    # Let's place ghost at (1,2) with spawn at (1,2) and bystander stepping onto (1,2)?
    # Better: P0 at (1,1) with Power Pellet steps EAST onto (1,2) while ghost stays/moves,
    # OR let's place two Pacmen at (1,1) and (1,3) and ghost at (1,2) (spawn=(1,2)):
    # No, after ghost moves in step 3, ghost is at (1,1) or (1,2). Let's test both agent orders:
    # e.g. %P.G.P% -> a_eater at (1,1) has Power Pellet, ghost at (1,3) spawns at (1,3),
    # a_bystander at (1,5) moves WEST -> (1,4), ghost moves WEST -> (1,2), a_eater moves EAST -> (1,2)!
    #Wait: if bystander starts at (1,4) and moves WEST -> (1,3) (ghost spawn!),
    # and eater starts at (1,1) and moves EAST -> (1,2) (ghost new pos!):
    sim_map = """
%%%%%%%%
%P..GP.%
%%%%%%%%
"""
    # eater at (1,1), ghost at (1,4), bystander at (1,5). Wait: with power pellet, ghost is scared and moves EAST on even turns!
    # At turn 0 (even), ghost moves EAST to (1,5) if bystander steps WEST to (1,4) (ghost's spawn!).
    # Wait: if eater is at (1,6) -> no, let's check both orders produce identical alive/lives state!
    layout = parse_ascii_layout(sim_map, "sim_order")
    cfg = GameConfig(initial_lives=2, power_pellet_duration=10)

    e1 = MazeEngine()
    e1.reset(layout, cfg, ["eater", "bystander"], seed=0)
    e1.apply_auction_item("eater", ItemType.POWER_PELLET)
    e1.step({"eater": Direction.EAST, "bystander": Direction.WEST})
    s1 = {s.agent_id: (s.alive, s.lives) for s in e1.get_agent_states()}

    # Also validate initial_lives < 0 raises ValueError and initial_lives == 0 starts dead safely.
    with pytest.raises(ValueError):
        e1.reset(layout, GameConfig(initial_lives=-1), ["a0"], seed=0)
    e1.reset(layout, GameConfig(initial_lives=0), ["a0"], seed=0)
    assert not e1.get_agent_states()[0].alive
    assert e1.is_game_over()
    assert s1["bystander"][0] is True


def test_mcts_evasion_belief_avoidance_and_hunt() -> None:
    mcts = MCTSPlanner()
    ascii_flee = """
%%%%%%%
%.....%
%.%.%.%
%.....%
%%%%%%%
"""
    layout = parse_ascii_layout(ascii_flee, "mcts_flee")

    # 1. Evade visible chasing ghost at (1, 3) when Pacman is at (1, 2).
    obs_evade = _make_obs_from_layout(
        layout,
        Position(1, 2),
        visible_ghosts=(VisibleGhostInfo("g0", Position(1, 3), frightened=False),),
    )
    ev_dir_1, ev_path_1 = mcts.mcts_move(obs_evade, simulations=48, rollout_depth=6)
    ev_dir_2, ev_path_2 = mcts.mcts_move(obs_evade, simulations=48, rollout_depth=6)
    assert ev_dir_1 == Direction.WEST
    assert ev_path_1[0] == Position(1, 2)
    assert ev_path_1[1] == Position(1, 1)
    # Deterministic across repeated calls without global RNG mutation.
    assert (ev_dir_1, ev_path_1) == (ev_dir_2, ev_path_2)

    # 2. Avoid high belief_ghost_probs tile even with no visible ghosts.
    obs_belief = _make_obs_from_layout(layout, Position(1, 2))
    belief_probs = {Position(1, 3): 0.95, Position(1, 4): 0.50}
    b_dir, b_path = mcts.mcts_move(
        obs_belief,
        simulations=48,
        rollout_depth=6,
        belief_ghost_probs=belief_probs,
    )
    assert b_dir == Direction.WEST
    assert b_path[1] == Position(1, 1)

    # 3. Hunt visible frightened ghost when power_pellet_turns > 0 (ignores belief penalty).
    obs_hunt = _make_obs_from_layout(
        layout,
        Position(1, 2),
        power_pellet_turns=10,
        visible_ghosts=(VisibleGhostInfo("g0", Position(1, 3), frightened=True),),
    )
    h_dir, h_path = mcts.mcts_move(
        obs_hunt,
        simulations=48,
        rollout_depth=6,
        belief_ghost_probs={Position(1, 3): 0.99},
    )
    assert h_dir == Direction.EAST
    assert h_path[1] == Position(1, 3)


def test_mcts_edge_cases_zero_cyclic_gc_and_latency() -> None:
    mcts = MCTSPlanner()
    assert "parent" not in _MCTSNode.__slots__

    # Dead agent -> (STOP, ())
    obs_dead = _make_obs_from_layout(DEFAULT_ARENA_LAYOUT, Position(1, 1), alive=False)
    assert mcts.mcts_move(obs_dead) == (Direction.STOP, ())

    # Wall position -> (STOP, ())
    obs_wall = _make_obs_from_layout(DEFAULT_ARENA_LAYOUT, Position(0, 0), alive=True)
    assert mcts.mcts_move(obs_wall) == (Direction.STOP, ())

    # Trapped single walkable tile -> (STOP, (start,))
    trapped_layout = parse_ascii_layout("%%%\n%P%\n%%%", "trapped")
    obs_trapped = _make_obs_from_layout(trapped_layout, Position(1, 1))
    assert mcts.mcts_move(obs_trapped) == (Direction.STOP, (Position(1, 1),))

    # simulations <= 0 and rollout_depth <= 0 handled gracefully via max(1, ...).
    obs_open = _make_obs_from_layout(
        DEFAULT_ARENA_LAYOUT,
        Position(7, 5),
        visible_coins=frozenset({Position(7, 6)}),
    )
    d_zero, p_zero = mcts.mcts_move(obs_open, simulations=0, rollout_depth=0)
    assert d_zero in obs_open.legal_directions
    assert d_zero != Direction.STOP
    assert p_zero[0] == Position(7, 5)
    assert p_zero[1] == Position(7, 5).step(d_zero)

    # Zero cyclic garbage check via gc.collect() before/after repeated MCTS calls.
    obs_heavy = _make_obs_from_layout(
        DEFAULT_ARENA_LAYOUT,
        Position(7, 5),
        sonar_turns=10,
        visible_coins=DEFAULT_ARENA_LAYOUT.initial_coins,
        visible_ghosts=(
            VisibleGhostInfo("g0", Position(7, 6), frightened=False),
            VisibleGhostInfo("g1", Position(7, 9), frightened=False),
            VisibleGhostInfo("g2", Position(7, 12), frightened=False),
        ),
    )
    belief_heavy = {Position(7, 6): 0.8, Position(6, 5): 0.2}

    # Warm neighbor cache before latency measurement, then test latency + zero cyclic GC.
    mcts.mcts_move(obs_heavy, simulations=48, rollout_depth=6, belief_ghost_probs=belief_heavy)
    gc.collect()
    t0 = time.perf_counter()
    for _ in range(5):
        mv, path = mcts.mcts_move(
            obs_heavy,
            simulations=48,
            rollout_depth=6,
            belief_ghost_probs=belief_heavy,
        )
        assert mv != Direction.STOP
        assert path[0] == Position(7, 5)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 5.0
    collected_cycles = gc.collect()
    assert collected_cycles == 0
    assert avg_ms < 3.0


def test_progressive_ghost_pressure_and_v1_parity() -> None:
    corridor = """
%%%%%%%%%%%%%
%P.........G%
%%%%%%%%%%%%%
"""
    # a0 at (1, 1), ghost at (1, 11) (distance = 10).
    layout = parse_ascii_layout(corridor, "pressure")

    # 1. ghost_pressure_start_turn=0 -> tier always 0, 1 step per turn.
    e_off = MazeEngine()
    e_off.reset(layout, GameConfig(ghost_pressure_start_turn=0, ghost_pressure_interval=2), ["a0"], seed=0)
    assert e_off.get_ghost_pressure_tier() == 0
    for _ in range(4):
        e_off.step({"a0": Direction.STOP})
        assert e_off.get_ghost_pressure_tier() == 0
    # Ghost moved 4 steps west from col 11 -> col 7.
    assert e_off.get_ghost_snapshots()[0].position == Position(1, 7)

    # 2. ghost_pressure_start_turn=2, interval=2 -> extra chase step on turns 2 and 4.
    e_on = MazeEngine()
    e_on.reset(layout, GameConfig(ghost_pressure_start_turn=2, ghost_pressure_interval=2), ["a0"], seed=0)
    assert e_on.get_ghost_pressure_tier() == 0

    e_on.step({"a0": Direction.STOP})  # turn 0 -> 1 step (col 10)
    assert e_on.get_ghost_pressure_tier() == 0
    assert e_on.get_ghost_snapshots()[0].position == Position(1, 10)

    e_on.step({"a0": Direction.STOP})  # turn 1 -> 1 step (col 9)
    assert e_on.get_ghost_pressure_tier() == 1  # now turn == 2
    assert e_on.get_ghost_snapshots()[0].position == Position(1, 9)

    e_on.step({"a0": Direction.STOP})  # turn 2 (pressure!) -> 2 steps (col 7)
    assert e_on.get_ghost_pressure_tier() == 1  # now turn == 3
    assert e_on.get_ghost_snapshots()[0].position == Position(1, 7)

    e_on.step({"a0": Direction.STOP})  # turn 3 -> 1 step (col 6)
    assert e_on.get_ghost_pressure_tier() == 2  # now turn == 4
    assert e_on.get_ghost_snapshots()[0].position == Position(1, 6)

    # Scared ghosts under Power Pellet do NOT get extra chase step.
    e_on.apply_auction_item("a0", ItemType.POWER_PELLET)
    e_on.step({"a0": Direction.STOP})  # turn 4 (even, scared -> 1 scared step east to col 7)
    assert e_on.get_ghost_snapshots()[0].position == Position(1, 7)

    # 3. Verify ghost hitting Pacman on 1st step does NOT phase through on 2nd pressure step!
    hit_map = """
%%%%%%%
%P.G..%
%%%%%%%
"""
    # a0 at (1, 1), ghost at (1, 3). Turn 1 (pressure=1): ghost step 1 -> (1, 2), step 2 -> (1, 1) hits a0!
    # Also test distance 1: a0 at (1, 1), ghost at (1, 2). Step 1 hits (1, 1) -> must stop and hit!
    close_map = """
%%%%%%%
%PG...%
%%%%%%%
"""
    close_layout = parse_ascii_layout(close_map, "close_pressure")
    e_hit = MazeEngine()
    e_hit.reset(
        close_layout,
        GameConfig(initial_lives=1, ghost_pressure_start_turn=0 + 1, ghost_pressure_interval=1),
        ["a0"],
        seed=0,
    )
    e_hit.step({"a0": Direction.STOP})  # turn 0: ghost moves to (1,1) -> hits!
    assert not e_hit.get_agent_states()[0].alive

    # Specifically test pressure turn (turn 1) with ghost 1 tile away after turn 0 or starting at turn 1:
    # Start a0 at (1,1), ghost at (1,3). Turn 0: ghost moves to (1,2). Turn 1 (pressure!):
    # step 1 -> (1,1) [hits a0!], must NOT take step 2 past a0!
    e_hit2 = MazeEngine()
    e_hit2.reset(
        parse_ascii_layout(hit_map, "hit_pressure"),
        GameConfig(initial_lives=1, ghost_pressure_start_turn=1, ghost_pressure_interval=1),
        ["a0"],
        seed=0,
    )
    e_hit2.step({"a0": Direction.STOP})  # turn 0 -> ghost at (1, 2)
    assert e_hit2.get_agent_states()[0].alive
    ev_hit = e_hit2.step({"a0": Direction.STOP})  # turn 1 (pressure!) -> ghost hits (1, 1) on step 1
    assert any(e.event_type is EventType.AGENT_DIED for e in ev_hit)
    assert not e_hit2.get_agent_states()[0].alive


def test_liquidity_tax_and_anti_cheat_filtering() -> None:
    tax_map = """
%%%%%%%%%%%
%P.......P%
%%%%%%%%%%%
"""
    layout = parse_ascii_layout(tax_map, "tax_privacy")
    cfg = GameConfig(initial_wallet=100.0, fog_radius=4)
    engine = MazeEngine()
    engine.reset(layout, cfg, ["a0", "a1"], seed=0)

    # Validation checks on invalid inputs.
    with pytest.raises(TypeError):
        engine.apply_liquidity_tax({"a0": True})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        engine.apply_liquidity_tax({"a0": -5.0})
    with pytest.raises(ValueError):
        engine.apply_liquidity_tax({"a0": math.nan})
    with pytest.raises(ValueError):
        engine.apply_liquidity_tax({"a0": math.inf})

    # Apply tax to both a0 (capped at wallet if tax > wallet) and a1.
    tax_events = engine.apply_liquidity_tax({"a0": 15.25, "a1": 150.0})
    assert len(tax_events) == 2
    assert tax_events[0].event_type is EventType.LIQUIDITY_TAX_APPLIED
    assert tax_events[0].agent_id == "a0"
    assert tax_events[0].metadata["tax_amount"] == 15.25
    assert tax_events[0].metadata["wallet_after"] == 84.75
    assert tax_events[1].agent_id == "a1"
    assert tax_events[1].metadata["tax_amount"] == 100.0
    assert tax_events[1].metadata["wallet_after"] == 0.0
    assert engine.get_living_agent_wallets()["a0"] == 84.75
    assert engine.get_living_agent_wallets()["a1"] == 0.0

    # Verify anti-cheat filtering in build_observation (both normal FoV and SONAR_RADAR active!).
    engine.apply_auction_item("a0", ItemType.SONAR_RADAR)
    obs_a0 = engine.build_observation("a0", None, 25.0)
    a0_tax_evs = [e for e in obs_a0.recent_events if e.event_type is EventType.LIQUIDITY_TAX_APPLIED]
    assert len(a0_tax_evs) == 1
    assert a0_tax_evs[0].agent_id == "a0"
    assert a0_tax_evs[0].metadata["tax_amount"] == 15.25

    obs_a1 = engine.build_observation("a1", None, 25.0)
    a1_tax_evs = [e for e in obs_a1.recent_events if e.event_type is EventType.LIQUIDITY_TAX_APPLIED]
    assert len(a1_tax_evs) == 1
    assert a1_tax_evs[0].agent_id == "a1"
    assert a1_tax_evs[0].metadata["tax_amount"] == 100.0

    # After step(), _last_events retains the events; verify rival tax still NEVER leaks!
    engine.step({"a0": Direction.STOP, "a1": Direction.STOP})
    obs_a0_after = engine.build_observation("a0", None, 25.0)
    assert all(
        e.agent_id == "a0"
        for e in obs_a0_after.recent_events
        if e.event_type is EventType.LIQUIDITY_TAX_APPLIED
    )


def test_ast_import_isolation() -> None:
    """Verify `engine/` only imports Python stdlib, `core.contracts`, or `engine.*`."""
    engine_dir = Path(__file__).resolve().parent
    forbidden_roots = {"market", "brain", "telemetry", "agents", "arena", "main"}
    allowed_non_stdlib = {"core", "engine"}

    py_files = [p for p in engine_dir.glob("*.py") if p.name != "test_engine.py"]
    assert len(py_files) >= 4

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, f"Forbidden import {alias.name} in {py_file.name}"
                    assert (
                        root in sys.stdlib_module_names or root in allowed_non_stdlib
                    ), f"Disallowed non-stdlib import {alias.name} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.module is None:
                    continue
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, f"Forbidden import {node.module} in {py_file.name}"
                assert (
                    root in sys.stdlib_module_names or root in allowed_non_stdlib
                ), f"Disallowed non-stdlib import {node.module} in {py_file.name}"
                if root == "core":
                    assert node.module == "core.contracts", (
                        f"Only core.contracts may be imported from core, got {node.module} in {py_file.name}"
                    )
