"""Static maze layout parsing and default Cyber-Arena map definitions."""

from __future__ import annotations

from core.contracts import Position, StaticMazeLayout

DEFAULT_ASCII_MAP: str = """\
%%%%%%%%%%%%%%%%%%%
%P.......%.......P%
%.%%.%%%.%.%%%.%%.%
%o..o.........o..o%
%.%%.%.%%%%%.%.%%.%
%....%...%...%....%
%.%%.%.%.%.%.%.%%.%
%.....G..G..G.....%
%.%%.%.%.%.%.%.%%.%
%....%...%...%....%
%.%%.%.%%%%%.%.%%.%
%o..o.........o..o%
%.%%.%%%.%.%%%.%%.%
%P.......%.......P%
%%%%%%%%%%%%%%%%%%%"""


def _select_corner_spawns(
    walkable_tiles: list[Position],
    existing: list[Position],
    height: int,
    width: int,
    count: int = 4,
) -> tuple[Position, ...]:
    """Deterministically fill Pacman spawn points up to `count` using corner-nearest tiles."""
    if not walkable_tiles:
        return ()

    corners = (
        Position(0, 0),
        Position(0, width - 1),
        Position(height - 1, 0),
        Position(height - 1, width - 1),
    )
    selected: list[Position] = list(existing)
    used = set(selected)

    for corner in corners:
        if len(selected) >= count:
            break
        candidates = [pos for pos in walkable_tiles if pos not in used]
        if not candidates:
            break
        best = min(candidates, key=lambda p: (p.manhattan_distance(corner), p.row, p.col))
        selected.append(best)
        used.add(best)

    if len(selected) < count:
        for pos in walkable_tiles:
            if len(selected) >= count:
                break
            if pos not in used:
                selected.append(pos)
                used.add(pos)

    while len(selected) < count:
        selected.append(walkable_tiles[len(selected) % len(walkable_tiles)])

    return tuple(selected[:count]) if len(existing) < count else tuple(selected)


def _select_center_ghost_spawns(
    walkable_tiles: list[Position],
    exclude: set[Position],
    height: int,
    width: int,
    count: int = 2,
) -> tuple[Position, ...]:
    """Deterministically select walkable ghost spawns nearest to the maze center."""
    if not walkable_tiles:
        return ()

    center = Position(height // 2, width // 2)
    preferred = [pos for pos in walkable_tiles if pos not in exclude]
    pool = preferred if preferred else walkable_tiles
    ordered = sorted(pool, key=lambda p: (p.manhattan_distance(center), p.row, p.col))
    return tuple(ordered[: min(count, len(ordered))])


def parse_ascii_layout(
    ascii_map: str,
    layout_name: str = "custom",
) -> StaticMazeLayout:
    """Parse an ASCII maze string into an immutable `StaticMazeLayout`.

    Legend:
    - `%`: Wall
    - `.` / `o`: Walkable tile with a coin
    - `P`: Pacman spawn point
    - `G` / `1`..`4`: Ghost spawn point
    - Any other character (e.g. space): Empty walkable tile
    """
    raw_lines = [line.rstrip("\r") for line in ascii_map.strip("\n").splitlines()]
    lines = [line for line in raw_lines if line != ""]
    if not lines:
        raise ValueError("ascii_map must contain at least one non-empty row")

    width = max(len(line) for line in lines)
    height = len(lines)
    if width == 0:
        raise ValueError("ascii_map must have non-zero width")

    walls_grid: list[tuple[bool, ...]] = []
    coins: set[Position] = set()
    pacman_spawns: list[Position] = []
    ghost_spawns: list[Position] = []
    walkable_tiles: list[Position] = []

    for row_idx, raw_line in enumerate(lines):
        padded = raw_line.ljust(width, "%")
        row_walls: list[bool] = []
        for col_idx, ch in enumerate(padded):
            pos = Position(row_idx, col_idx)
            if ch == "%":
                row_walls.append(True)
                continue

            row_walls.append(False)
            walkable_tiles.append(pos)
            if ch in (".", "o"):
                coins.add(pos)
            elif ch == "P":
                pacman_spawns.append(pos)
            elif ch in ("G", "1", "2", "3", "4"):
                ghost_spawns.append(pos)

        walls_grid.append(tuple(row_walls))

    if not walkable_tiles:
        raise ValueError("ascii_map must contain at least one walkable tile")

    if len(pacman_spawns) < 4:
        final_pacman_spawns = _select_corner_spawns(
            walkable_tiles=walkable_tiles,
            existing=pacman_spawns,
            height=height,
            width=width,
            count=4,
        )
    else:
        final_pacman_spawns = tuple(pacman_spawns)

    if not ghost_spawns:
        final_ghost_spawns = _select_center_ghost_spawns(
            walkable_tiles=walkable_tiles,
            exclude=set(final_pacman_spawns),
            height=height,
            width=width,
            count=2,
        )
    else:
        final_ghost_spawns = tuple(ghost_spawns)

    return StaticMazeLayout(
        width=width,
        height=height,
        walls=tuple(walls_grid),
        spawn_points=final_pacman_spawns,
        ghost_spawns=final_ghost_spawns,
        layout_name=layout_name,
        initial_coins=frozenset(coins),
        total_walkable_tiles=len(walkable_tiles),
    )


DEFAULT_ARENA_LAYOUT: StaticMazeLayout = parse_ascii_layout(
    DEFAULT_ASCII_MAP,
    layout_name="cyber_arena",
)
