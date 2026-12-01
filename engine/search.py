"""Observation-scoped search, Minimax Alpha-Beta, and UCB1 MCTS path planners."""

from __future__ import annotations

import heapq
import math
import random
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field

from core.contracts import (
    AgentObservation,
    Direction,
    Position,
    StaticMazeLayout,
    VisibleGhostInfo,
)

_CARDINAL_DIRECTIONS: tuple[Direction, ...] = (
    Direction.NORTH,
    Direction.SOUTH,
    Direction.EAST,
    Direction.WEST,
)


def _direction_between(src: Position, dst: Position) -> Direction:
    dr = dst.row - src.row
    dc = dst.col - src.col
    for direction in _CARDINAL_DIRECTIONS:
        if direction.delta == (dr, dc):
            return direction
    return Direction.STOP


def _reconstruct_path(
    parent: dict[Position, Position | None],
    goal: Position,
) -> tuple[Position, ...]:
    path: list[Position] = []
    curr: Position | None = goal
    while curr is not None:
        path.append(curr)
        curr = parent[curr]
    path.reverse()
    return tuple(path)


@dataclass(slots=True)
class _MinimaxContext:
    pos_map: dict[Position, tuple[Position, ...]]
    visible_coins: frozenset[Position]
    tracked_frightened: tuple[bool, ...]
    hunting: bool
    has_shield: bool
    deadline: float
    node_count: int = 0


def _mm_evaluate(
    ctx: _MinimaxContext,
    p_pos: Position,
    g_pos_tuple: tuple[Position, ...],
) -> float:
    mobility = float(len(ctx.pos_map.get(p_pos, ())))
    coin_term = 0.0
    visible_coins = ctx.visible_coins
    if visible_coins:
        if p_pos in visible_coins:
            coin_term = 6.0
        else:
            min_coin_d = min(p_pos.manhattan_distance(c) for c in visible_coins)
            coin_term = -0.6 * min_coin_d

    tracked_frightened = ctx.tracked_frightened
    if ctx.hunting:
        fright_dists = [
            p_pos.manhattan_distance(gp)
            for gp, fr in zip(g_pos_tuple, tracked_frightened)
            if fr
        ]
        score = (-12.0 * min(fright_dists)) if fright_dists else 0.0
        for gp, fr in zip(g_pos_tuple, tracked_frightened):
            if not fr:
                d = p_pos.manhattan_distance(gp)
                score -= 20.0 / (d + 0.5)
        return score + 0.4 * mobility + coin_term

    dists = [p_pos.manhattan_distance(gp) for gp in g_pos_tuple]
    min_d = min(dists)
    score = 6.0 * min(min_d, 8) - (55.0 / (min_d + 0.5))
    for d in dists:
        score -= 12.0 / (d + 1.0)
    return score + 1.8 * mobility + coin_term


def _mm_order_pacman_moves(
    ctx: _MinimaxContext,
    p_pos: Position,
    g_pos_tuple: tuple[Position, ...],
) -> list[Position]:
    adj = list(ctx.pos_map.get(p_pos, ()))
    if len(adj) <= 1:
        return adj
    if ctx.hunting:
        targets = [
            gp
            for gp, fr in zip(g_pos_tuple, ctx.tracked_frightened)
            if fr
        ]
        if targets:
            adj.sort(key=lambda pos: (min(pos.manhattan_distance(t) for t in targets), pos))
            return adj
    pos_map = ctx.pos_map
    adj.sort(
        key=lambda pos: (
            -min(pos.manhattan_distance(gp) for gp in g_pos_tuple),
            -len(pos_map.get(pos, ())),
            pos,
        )
    )
    return adj


def _mm_order_ghost_moves(
    ctx: _MinimaxContext,
    g_pos: Position,
    p_pos: Position,
    is_frightened: bool,
) -> list[Position]:
    adj = list(ctx.pos_map.get(g_pos, ()))
    if not adj:
        return [g_pos]
    if len(adj) <= 1:
        return adj
    if is_frightened:
        adj.sort(key=lambda pos: (-pos.manhattan_distance(p_pos), pos))
    else:
        adj.sort(key=lambda pos: (pos.manhattan_distance(p_pos), pos))
    return adj


def _mm_alphabeta(
    ctx: _MinimaxContext,
    p_pos: Position,
    g_pos_tuple: tuple[Position, ...],
    depth_rem: int,
    maximizing: bool,
    alpha: float,
    beta: float,
    p_prev: Position | None,
    g_prev_tuple: tuple[Position, ...] | None,
) -> float:
    ctx.node_count += 1
    tracked_frightened = ctx.tracked_frightened
    for idx, (gp, fr) in enumerate(zip(g_pos_tuple, tracked_frightened)):
        g_prev = g_prev_tuple[idx] if g_prev_tuple is not None else None
        collided = (p_pos == gp) or (
            p_prev is not None and g_prev is not None and p_pos == g_prev and p_prev == gp
        )
        if collided:
            if ctx.hunting and fr:
                return 1000.0 + depth_rem * 25.0
            if not fr and not ctx.has_shield:
                return -1000.0 - depth_rem * 25.0

    if depth_rem <= 0 or ((ctx.node_count & 63) == 0 and time.perf_counter() >= ctx.deadline):
        return _mm_evaluate(ctx, p_pos, g_pos_tuple)

    if maximizing:
        value = float("-inf")
        for nxt in _mm_order_pacman_moves(ctx, p_pos, g_pos_tuple):
            child_val = _mm_alphabeta(
                ctx,
                nxt,
                g_pos_tuple,
                depth_rem - 1,
                False,
                alpha,
                beta,
                p_pos,
                g_pos_tuple,
            )
            if child_val > value:
                value = child_val
            if value > alpha:
                alpha = value
            if beta <= alpha:
                break
        return value

    value = float("inf")
    if len(g_pos_tuple) == 1:
        g0_moves = _mm_order_ghost_moves(ctx, g_pos_tuple[0], p_pos, tracked_frightened[0])
        for g0_nxt in g0_moves:
            child_val = _mm_alphabeta(
                ctx,
                p_pos,
                (g0_nxt,),
                depth_rem - 1,
                True,
                alpha,
                beta,
                p_pos,
                g_pos_tuple,
            )
            if child_val < value:
                value = child_val
            if value < beta:
                beta = value
            if beta <= alpha:
                break
        return value

    g0_moves = _mm_order_ghost_moves(ctx, g_pos_tuple[0], p_pos, tracked_frightened[0])[:3]
    g1_moves = _mm_order_ghost_moves(ctx, g_pos_tuple[1], p_pos, tracked_frightened[1])[:3]
    pruned = False
    for g0_nxt in g0_moves:
        for g1_nxt in g1_moves:
            child_val = _mm_alphabeta(
                ctx,
                p_pos,
                (g0_nxt, g1_nxt),
                depth_rem - 1,
                True,
                alpha,
                beta,
                p_pos,
                g_pos_tuple,
            )
            if child_val < value:
                value = child_val
            if value < beta:
                beta = value
            if beta <= alpha:
                pruned = True
                break
        if pruned:
            break
    return value


_LayoutCache = dict[
    tuple[str, int, int, tuple[tuple[bool, ...], ...]],
    tuple[
        dict[Position, tuple[tuple[Direction, Position], ...]],
        dict[Position, tuple[Position, ...]],
    ],
]


def _get_neighbor_maps_from_cache(
    cache: _LayoutCache,
    layout: StaticMazeLayout,
) -> tuple[
    dict[Position, tuple[tuple[Direction, Position], ...]],
    dict[Position, tuple[Position, ...]],
]:
    key = (layout.layout_name, layout.width, layout.height, layout.walls)
    cached = cache.get(key)
    if cached is not None:
        return cached
    if len(cache) >= 4:
        cache.clear()
    dir_map: dict[Position, tuple[tuple[Direction, Position], ...]] = {}
    pos_map: dict[Position, tuple[Position, ...]] = {}
    walls = layout.walls
    h = layout.height
    w = layout.width
    for r in range(h):
        row_w = walls[r]
        for c in range(w):
            if not row_w[c]:
                p = Position(r, c)
                nbrs = layout.walkable_neighbors(p)
                dir_map[p] = nbrs
                pos_map[p] = tuple(nxt for _, nxt in nbrs)
    entry = (dir_map, pos_map)
    cache[key] = entry
    return entry


class PathPlanner:
    """Observation-scoped search & Minimax advisor (never holds hidden world state)."""

    __slots__ = ("_layout_cache",)

    def __init__(self) -> None:
        # Maps layout key -> (dir+pos neighbors map, pos-only neighbors map)
        self._layout_cache: _LayoutCache = {}

    def _get_neighbor_maps(
        self, layout: StaticMazeLayout
    ) -> tuple[
        dict[Position, tuple[tuple[Direction, Position], ...]],
        dict[Position, tuple[Position, ...]],
    ]:
        return _get_neighbor_maps_from_cache(self._layout_cache, layout)

    def bfs_explore(
        self,
        observation: AgentObservation,
    ) -> tuple[Direction, tuple[Position, ...]]:
        """BFS to nearest unexplored tile, falling back to visible/remembered coins."""
        start = observation.self_state.position
        layout = observation.static_layout
        if not observation.self_state.alive or layout.is_wall(start):
            return (Direction.STOP, ())

        explored = observation.explored_tiles
        visible_coins = observation.visible_coins
        remembered_coins = observation.remembered_coins

        if (
            layout.total_walkable_tiles > 0
            and len(explored) >= layout.total_walkable_tiles
            and not visible_coins
            and not remembered_coins
        ):
            return self._fallback_safe_move(observation)

        dir_map, _ = self._get_neighbor_maps(layout)
        queue: deque[Position] = deque([start])
        parent: dict[Position, Position | None] = {start: None}

        first_unexplored: Position | None = None
        first_visible_coin: Position | None = None
        first_remembered_coin: Position | None = None

        while queue:
            curr = queue.popleft()
            if curr != start:
                if curr not in explored:
                    first_unexplored = curr
                    break
                if first_visible_coin is None and curr in visible_coins:
                    first_visible_coin = curr
                if first_remembered_coin is None and curr in remembered_coins:
                    first_remembered_coin = curr

            for _, nxt in dir_map.get(curr, ()):
                if nxt not in parent:
                    parent[nxt] = curr
                    queue.append(nxt)

        target = first_unexplored or first_visible_coin or first_remembered_coin
        if target is not None:
            path = _reconstruct_path(parent, target)
            if len(path) >= 2:
                return (_direction_between(start, path[1]), path)

        return self._fallback_safe_move(observation)

    def dfs_explore(
        self,
        observation: AgentObservation,
    ) -> tuple[Direction, tuple[Position, ...]]:
        """Iterative DFS toward unexplored tiles, falling back to coins or safe moves."""
        start = observation.self_state.position
        layout = observation.static_layout
        if not observation.self_state.alive or layout.is_wall(start):
            return (Direction.STOP, ())

        explored = observation.explored_tiles
        visible_coins = observation.visible_coins
        remembered_coins = observation.remembered_coins

        stack: list[Position] = [start]
        parent: dict[Position, Position | None] = {start: None}
        visited: set[Position] = set()

        first_unexplored: Position | None = None
        first_visible_coin: Position | None = None
        first_remembered_coin: Position | None = None

        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)

            if curr != start:
                if curr not in explored:
                    first_unexplored = curr
                    break
                if first_visible_coin is None and curr in visible_coins:
                    first_visible_coin = curr
                if first_remembered_coin is None and curr in remembered_coins:
                    first_remembered_coin = curr

            neighbors = layout.walkable_neighbors(curr)
            for _, nxt in reversed(neighbors):
                if nxt not in visited and nxt not in parent:
                    parent[nxt] = curr
                    stack.append(nxt)

        target = first_unexplored or first_visible_coin or first_remembered_coin
        if target is not None:
            path = _reconstruct_path(parent, target)
            if len(path) >= 2:
                return (_direction_between(start, path[1]), path)

        return self._fallback_safe_move(observation)

    def astar_path(
        self,
        observation: AgentObservation,
        goal: Position,
    ) -> tuple[Direction, tuple[Position, ...]]:
        """Heapq-based A* with separate g-cost and deterministic Position tie-breaking."""
        start = observation.self_state.position
        layout = observation.static_layout
        if not observation.self_state.alive or layout.is_wall(start) or layout.is_wall(goal):
            return (Direction.STOP, ())
        if start == goal:
            return (Direction.STOP, (start,))

        dir_map, _ = self._get_neighbor_maps(layout)
        g_score: dict[Position, int] = {start: 0}
        parent: dict[Position, Position | None] = {start: None}
        closed: set[Position] = set()
        h0 = start.manhattan_distance(goal)
        open_heap: list[tuple[int, int, Position]] = [(h0, h0, start)]

        while open_heap:
            _, _, curr = heapq.heappop(open_heap)
            if curr in closed:
                continue
            if curr == goal:
                path = _reconstruct_path(parent, goal)
                if len(path) >= 2:
                    return (_direction_between(start, path[1]), path)
                return (Direction.STOP, (start,))

            closed.add(curr)
            curr_g = g_score[curr]

            for _, nxt in dir_map.get(curr, ()):
                if nxt in closed:
                    continue
                tentative_g = curr_g + 1
                prev_g = g_score.get(nxt)
                if prev_g is None or tentative_g < prev_g:
                    g_score[nxt] = tentative_g
                    parent[nxt] = curr
                    h = nxt.manhattan_distance(goal)
                    heapq.heappush(open_heap, (tentative_g + h, h, nxt))

        return (Direction.STOP, ())

    def minimax_move(
        self,
        observation: AgentObservation,
        depth: int = 4,
    ) -> tuple[Direction, tuple[Position, ...]]:
        """Depth-limited Minimax with Alpha-Beta pruning over Fog-of-War state."""
        start = observation.self_state.position
        layout = observation.static_layout
        if not observation.self_state.alive or layout.is_wall(start):
            return (Direction.STOP, ())

        dir_map, pos_map = self._get_neighbor_maps(layout)
        root_neighbors = dir_map.get(start, ())
        if not root_neighbors:
            return (Direction.STOP, (start,))

        visible_ghosts = observation.visible_ghosts
        if not visible_ghosts:
            return self._no_ghost_move(observation, start, root_neighbors)

        has_power = observation.self_state.power_pellet_turns > 0
        has_shield = observation.self_state.grace_shield_turns > 0
        hunting = has_power and any(g.frightened for g in visible_ghosts)

        # Select up to 2 nearest relevant ghosts for MIN branching to stay well under 1.5 ms.
        ordered_ghosts = self._select_tracked_ghosts(start, visible_ghosts, hunting)
        tracked_positions = tuple(g.position for g in ordered_ghosts)
        tracked_frightened = tuple(g.frightened for g in ordered_ghosts)

        all_ghost_positions = tuple(g.position for g in visible_ghosts)
        all_ghost_frightened = tuple(g.frightened for g in visible_ghosts)

        ctx = _MinimaxContext(
            pos_map=pos_map,
            visible_coins=observation.visible_coins,
            tracked_frightened=tracked_frightened,
            hunting=hunting,
            has_shield=has_shield,
            deadline=time.perf_counter() + 0.0014,
        )
        max_plies = max(1, depth)

        # Root evaluation (MAX ply = 0).
        best_dir = root_neighbors[0][0]
        best_next = root_neighbors[0][1]
        best_val = float("-inf")
        alpha = float("-inf")
        beta = float("inf")

        ordered_root_positions = _mm_order_pacman_moves(ctx, start, tracked_positions)
        pos_to_dir = {nxt: direction for direction, nxt in root_neighbors}

        # Check non-tracked distant ghosts too via initial heuristic bias if any.
        extra_ghosts = [
            gp
            for gp, fr in zip(all_ghost_positions, all_ghost_frightened)
            if gp not in tracked_positions and not fr
        ]

        for nxt in ordered_root_positions:
            val = _mm_alphabeta(
                ctx,
                nxt,
                tracked_positions,
                max_plies - 1,
                False,
                alpha,
                beta,
                start,
                tracked_positions,
            )
            if extra_ghosts and not has_shield:
                min_extra = min(nxt.manhattan_distance(eg) for eg in extra_ghosts)
                if min_extra <= 1:
                    val -= 200.0
            if val > best_val:
                best_val = val
                best_next = nxt
                best_dir = pos_to_dir[nxt]
            if val > alpha:
                alpha = val

        return (best_dir, (start, best_next))

    @staticmethod
    def _select_tracked_ghosts(
        start: Position,
        visible_ghosts: tuple[VisibleGhostInfo, ...],
        hunting: bool,
    ) -> tuple[VisibleGhostInfo, ...]:
        if len(visible_ghosts) <= 2:
            return tuple(
                sorted(
                    visible_ghosts,
                    key=lambda g: (start.manhattan_distance(g.position), g.ghost_id),
                )
            )
        if hunting:
            ordered = sorted(
                visible_ghosts,
                key=lambda g: (0 if g.frightened else 1, start.manhattan_distance(g.position), g.ghost_id),
            )
        else:
            ordered = sorted(
                visible_ghosts,
                key=lambda g: (start.manhattan_distance(g.position), g.ghost_id),
            )
        return tuple(ordered[:2])

    @staticmethod
    def _no_ghost_move(
        observation: AgentObservation,
        start: Position,
        neighbors: tuple[tuple[Direction, Position], ...],
    ) -> tuple[Direction, tuple[Position, ...]]:
        coins = observation.visible_coins or observation.remembered_coins
        if coins:
            best_dir, best_pos = min(
                neighbors,
                key=lambda item: (
                    min(item[1].manhattan_distance(c) for c in coins),
                    -len(observation.static_layout.walkable_neighbors(item[1])),
                    item[1],
                ),
            )
            return (best_dir, (start, best_pos))

        best_dir, best_pos = max(
            neighbors,
            key=lambda item: (
                1 if item[1] not in observation.explored_tiles else 0,
                len(observation.static_layout.walkable_neighbors(item[1])),
            ),
        )
        return (best_dir, (start, best_pos))

    @staticmethod
    def _fallback_safe_move(
        observation: AgentObservation,
    ) -> tuple[Direction, tuple[Position, ...]]:
        start = observation.self_state.position
        neighbors = observation.static_layout.walkable_neighbors(start)
        if not neighbors:
            return (Direction.STOP, (start,))

        chasing_ghosts = [
            g.position
            for g in observation.visible_ghosts
            if not (observation.self_state.power_pellet_turns > 0 and g.frightened)
        ]
        if chasing_ghosts:
            best_dir, best_pos = max(
                neighbors,
                key=lambda item: (
                    min(item[1].manhattan_distance(gp) for gp in chasing_ghosts),
                    len(observation.static_layout.walkable_neighbors(item[1])),
                ),
            )
            return (best_dir, (start, best_pos))

        best_dir, best_pos = max(
            neighbors,
            key=lambda item: len(observation.static_layout.walkable_neighbors(item[1])),
        )
        return (best_dir, (start, best_pos))


@dataclass(slots=True)
class _MCTSNode:
    """UCB1 MCTS node without parent backpointer to guarantee zero cyclic garbage."""

    pos: Position
    visits: int = 0
    total_value: float = 0.0
    untried_moves: list[Position] = field(default_factory=list)
    children: list[_MCTSNode] = field(default_factory=list)


@dataclass(slots=True)
class _MCTSContext:
    pos_map: dict[Position, tuple[Position, ...]]
    visible_coins: frozenset[Position]
    remembered_coins: frozenset[Position]
    explored_tiles: frozenset[Position]
    chasing_ghosts: tuple[Position, ...]
    frightened_ghosts: tuple[Position, ...]
    belief_ghost_probs: Mapping[Position, float] | None
    has_power: bool
    has_shield: bool
    rng: random.Random


def _mcts_untried_moves(
    pos_map: dict[Position, tuple[Position, ...]],
    pos: Position,
    prev_pos: Position | None,
) -> list[Position]:
    nbrs = pos_map.get(pos, ())
    if prev_pos is not None and len(nbrs) > 1:
        return [p for p in nbrs if p != prev_pos]
    return list(nbrs)


def _mcts_step_priority(ctx: _MCTSContext, pos: Position) -> float:
    score = 0.5 * len(ctx.pos_map.get(pos, ()))
    if ctx.chasing_ghosts and not ctx.has_shield:
        min_gd = min(pos.manhattan_distance(gp) for gp in ctx.chasing_ghosts)
        if min_gd == 0:
            score -= 200.0
        elif min_gd == 1:
            score -= 50.0
        else:
            score += 2.0 * min(min_gd, 6)
    if ctx.belief_ghost_probs is not None and not ctx.has_power:
        prob = max(0.0, float(ctx.belief_ghost_probs.get(pos, 0.0)))
        if prob > 0.0:
            score -= 80.0 * prob
    if ctx.frightened_ghosts:
        min_fd = min(pos.manhattan_distance(fg) for fg in ctx.frightened_ghosts)
        score += 50.0 if min_fd == 0 else -4.0 * min_fd
    if pos in ctx.visible_coins:
        score += 15.0
    elif pos in ctx.remembered_coins:
        score += 5.0
    if pos not in ctx.explored_tiles:
        score += 4.0
    return score + ctx.rng.random() * 0.05


def _mcts_rollout_and_evaluate(
    ctx: _MCTSContext,
    path: list[_MCTSNode],
    max_depth: int,
) -> float:
    traj = [node.pos for node in path]
    curr = traj[-1]
    prev = traj[-2] if len(traj) >= 2 else None
    rem_steps = max_depth - (len(traj) - 1)

    pos_map = ctx.pos_map
    rng = ctx.rng
    for _ in range(rem_steps):
        nbrs = pos_map.get(curr, ())
        if not nbrs:
            break
        if prev is not None and len(nbrs) > 1:
            candidates = [p for p in nbrs if p != prev]
        else:
            candidates = list(nbrs)
        if len(candidates) == 1:
            nxt = candidates[0]
        elif rng.random() < 0.72:
            nxt = max(candidates, key=lambda p: _mcts_step_priority(ctx, p))
        else:
            nxt = candidates[rng.randrange(len(candidates))]
        traj.append(nxt)
        prev = curr
        curr = nxt

    ghosts = list(ctx.chasing_ghosts)
    frightened = list(ctx.frightened_ghosts)
    seen_coins: set[Position] = set()
    seen_unexplored: set[Position] = set()
    belief_probs = ctx.belief_ghost_probs if not ctx.has_power else None
    has_danger_belief = belief_probs is not None and len(belief_probs) > 0

    score = 0.0
    died = False
    discount = 1.0

    for step_idx in range(1, len(traj)):
        p_prev = traj[step_idx - 1]
        p_curr = traj[step_idx]

        if ghosts and not ctx.has_shield:
            for gi in range(len(ghosts)):
                g_prev = ghosts[gi]
                if p_curr == g_prev:
                    score -= 120.0 * discount
                    died = True
                    break
                g_nbrs = pos_map.get(g_prev, ())
                g_next = (
                    min(g_nbrs, key=lambda gp: (gp.manhattan_distance(p_curr), gp))
                    if g_nbrs
                    else g_prev
                )
                ghosts[gi] = g_next
                if p_curr == g_next or (p_prev == g_next and p_curr == g_prev):
                    score -= 120.0 * discount
                    died = True
                    break
            if died:
                break
        elif ghosts and ctx.has_shield:
            for g_pos in ghosts:
                if p_curr == g_pos:
                    score -= 10.0 * discount

        if belief_probs is not None:
            prob = max(0.0, float(belief_probs.get(p_curr, 0.0)))
            if prob > 0.0:
                score -= 90.0 * prob * discount
            adj_prob = 0.0
            for adj in pos_map.get(p_curr, ()):
                ap = max(0.0, float(belief_probs.get(adj, 0.0)))
                if ap > adj_prob:
                    adj_prob = ap
            if adj_prob > 0.0:
                score -= 25.0 * adj_prob * discount

        if frightened:
            eaten_idx = -1
            for fi, fg in enumerate(frightened):
                if p_curr == fg:
                    eaten_idx = fi
                    break
            if eaten_idx >= 0:
                score += 100.0 * discount
                frightened.pop(eaten_idx)
            elif step_idx % 2 == 0:
                for fi, fg in enumerate(frightened):
                    f_nbrs = pos_map.get(fg, ())
                    if f_nbrs:
                        f_next = max(f_nbrs, key=lambda gp: (gp.manhattan_distance(p_curr), -gp.row, -gp.col))
                        frightened[fi] = f_next
                        if p_curr == f_next or (p_prev == f_next and p_curr == fg):
                            score += 100.0 * discount
                            frightened.pop(fi)
                            break

        if p_curr in ctx.visible_coins and p_curr not in seen_coins:
            seen_coins.add(p_curr)
            score += 22.0 * discount
        elif p_curr in ctx.remembered_coins and p_curr not in seen_coins:
            seen_coins.add(p_curr)
            score += 8.0 * discount

        if p_curr not in ctx.explored_tiles and p_curr not in seen_unexplored:
            seen_unexplored.add(p_curr)
            score += 7.0 * discount

        if len(pos_map.get(p_curr, ())) <= 1:
            if ghosts or has_danger_belief:
                score -= 16.0 * discount
            else:
                score -= 4.0 * discount

        discount *= 0.90

    if not died:
        p_end = traj[-1]
        score += 1.0 * len(pos_map.get(p_end, ()))
        if ghosts and not ctx.has_shield:
            min_gd = min(p_end.manhattan_distance(gp) for gp in ghosts)
            score += 5.0 * min(min_gd, 6) - (18.0 / (min_gd + 0.5))
        if frightened:
            min_fg = min(p_end.manhattan_distance(fg) for fg in frightened)
            score += max(0.0, 35.0 - 6.0 * min_fg)
        if ctx.visible_coins:
            min_cd: int | None = None
            for c_pos in ctx.visible_coins:
                if c_pos not in seen_coins:
                    d = p_end.manhattan_distance(c_pos)
                    if min_cd is None or d < min_cd:
                        min_cd = d
            if min_cd is not None:
                score -= 1.2 * min_cd

    return score / 100.0


class MCTSPlanner:
    """Observation-scoped UCB1 MCTS advisor (never holds hidden world state)."""

    __slots__ = ("_layout_cache",)

    def __init__(self) -> None:
        self._layout_cache: _LayoutCache = {}

    def _get_neighbor_maps(
        self, layout: StaticMazeLayout
    ) -> tuple[
        dict[Position, tuple[tuple[Direction, Position], ...]],
        dict[Position, tuple[Position, ...]],
    ]:
        return _get_neighbor_maps_from_cache(self._layout_cache, layout)

    def mcts_move(
        self,
        observation: AgentObservation,
        simulations: int = 48,
        rollout_depth: int = 6,
        ucb_c: float = 1.4142135623730951,
        belief_ghost_probs: Mapping[Position, float] | None = None,
    ) -> tuple[Direction, tuple[Position, ...]]:
        """Run deterministic, deadline-bounded UCB1 MCTS from AgentObservation only."""
        start = observation.self_state.position
        layout = observation.static_layout
        if not observation.self_state.alive or layout.is_wall(start):
            return (Direction.STOP, ())

        dir_map, pos_map = self._get_neighbor_maps(layout)
        root_neighbors = dir_map.get(start, ())
        if not root_neighbors:
            return (Direction.STOP, (start,))
        if len(root_neighbors) == 1:
            only_dir, only_pos = root_neighbors[0]
            return (only_dir, (start, only_pos))

        n_sims = max(1, int(simulations))
        max_depth = max(1, int(rollout_depth))
        c = max(0.0, float(ucb_c))

        seed_val = (
            ((observation.turn & 0xFFFFFFFF) * 0x9E3779B1)
            ^ ((start.row & 0xFFFF) * 0x85EBCA77)
            ^ ((start.col & 0xFFFF) * 0xC2B2AE3D)
            ^ (n_sims & 0xFFFFFFFF)
        )
        rng = random.Random(seed_val)

        has_power = observation.self_state.power_pellet_turns > 0
        has_shield = observation.self_state.grace_shield_turns > 0
        visible_ghosts = observation.visible_ghosts
        chasing_ghosts = tuple(
            g.position
            for g in visible_ghosts
            if not (has_power and g.frightened)
        )
        frightened_ghosts = tuple(
            g.position
            for g in visible_ghosts
            if has_power and g.frightened
        )
        if len(chasing_ghosts) > 3:
            chasing_ghosts = tuple(
                sorted(chasing_ghosts, key=lambda gp: (start.manhattan_distance(gp), gp))[:3]
            )
        if len(frightened_ghosts) > 3:
            frightened_ghosts = tuple(
                sorted(frightened_ghosts, key=lambda gp: (start.manhattan_distance(gp), gp))[:3]
            )

        ctx = _MCTSContext(
            pos_map=pos_map,
            visible_coins=observation.visible_coins,
            remembered_coins=observation.remembered_coins,
            explored_tiles=observation.explored_tiles,
            chasing_ghosts=chasing_ghosts,
            frightened_ghosts=frightened_ghosts,
            belief_ghost_probs=belief_ghost_probs,
            has_power=has_power,
            has_shield=has_shield,
            rng=rng,
        )

        pos_to_dir = {nxt: direction for direction, nxt in root_neighbors}
        root = _MCTSNode(
            pos=start,
            untried_moves=[nxt for _, nxt in root_neighbors],
        )

        deadline = time.perf_counter() + 0.0012
        for sim_idx in range(n_sims):
            if sim_idx > 0 and time.perf_counter() >= deadline:
                break

            node = root
            path: list[_MCTSNode] = [root]

            # 1. Selection via UCB1
            while not node.untried_moves and node.children and (len(path) - 1) < max_depth:
                log_parent = math.log(max(1, node.visits))
                best_child = node.children[0]
                best_ucb = float("-inf")
                for child in node.children:
                    ucb = (child.total_value / child.visits) + c * math.sqrt(log_parent / child.visits)
                    if ucb > best_ucb:
                        best_ucb = ucb
                        best_child = child
                node = best_child
                path.append(node)

            # 2. Expansion (swap-pop for O(1) without parent pointers)
            if node.untried_moves and (len(path) - 1) < max_depth:
                pick_idx = rng.randrange(len(node.untried_moves))
                next_pos = node.untried_moves[pick_idx]
                node.untried_moves[pick_idx] = node.untried_moves[-1]
                node.untried_moves.pop()
                child = _MCTSNode(
                    pos=next_pos,
                    untried_moves=_mcts_untried_moves(pos_map, next_pos, node.pos),
                )
                node.children.append(child)
                path.append(child)

            # 3. Rollout & Evaluation
            value = _mcts_rollout_and_evaluate(ctx, path, max_depth)

            # 4. Backpropagation along explicit path list
            for p_node in path:
                p_node.visits += 1
                p_node.total_value += value

        if not root.children:
            first_dir, first_pos = root_neighbors[0]
            return (first_dir, (start, first_pos))

        best_root_child = max(
            root.children,
            key=lambda ch: (
                ch.visits,
                ch.total_value / ch.visits if ch.visits > 0 else float("-inf"),
                -ch.pos.row,
                -ch.pos.col,
            ),
        )

        planned: list[Position] = [start]
        curr_node: _MCTSNode | None = best_root_child
        seen_in_path: set[Position] = {start}
        while curr_node is not None and len(planned) <= max_depth:
            planned.append(curr_node.pos)
            seen_in_path.add(curr_node.pos)
            if not curr_node.children:
                break
            next_candidates = [ch for ch in curr_node.children if ch.pos not in seen_in_path]
            if not next_candidates:
                break
            curr_node = max(
                next_candidates,
                key=lambda ch: (
                    ch.visits,
                    ch.total_value / ch.visits if ch.visits > 0 else float("-inf"),
                ),
            )

        return (pos_to_dir[best_root_child.pos], tuple(planned))
