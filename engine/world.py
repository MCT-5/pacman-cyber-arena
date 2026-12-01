"""Authoritative maze physics, Fog of War, ghosts, and item effect engine."""

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from core.contracts import (
    ActiveEffect,
    AgentObservation,
    Direction,
    EffectType,
    EventType,
    GameConfig,
    GameEvent,
    GhostMode,
    GhostTelemetrySnapshot,
    ItemType,
    Position,
    PublicAuctionState,
    PublicAuctionSummary,
    SelfAgentState,
    StaticMazeLayout,
    VisibleAgentInfo,
    VisibleGhostInfo,
    compute_score,
)


@dataclass(slots=True)
class _AgentRuntime:
    agent_id: str
    spawn_point: Position
    position: Position
    wallet: float
    lives: int
    grace_shield_turns: int = 0
    power_pellet_turns: int = 0
    sonar_turns: int = 0
    emp_turns: int = 0
    emp_source_id: str | None = None
    turns_survived: int = 0
    alive: bool = True
    explored_tiles: set[Position] = field(default_factory=set)
    remembered_coins: set[Position] = field(default_factory=set)
    coins_collected: int = 0
    ghosts_eaten: int = 0
    deaths: int = 0


@dataclass(slots=True)
class _GhostRuntime:
    ghost_id: str
    spawn_position: Position
    position: Position
    last_dir: Direction = Direction.STOP
    bribed_target_id: str | None = None
    bribed_turns: int = 0
    bribe_path: tuple[Position, ...] = ()


def _direction_between(src: Position, dst: Position) -> Direction:
    dr = dst.row - src.row
    dc = dst.col - src.col
    for direction in (Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST):
        if direction.delta == (dr, dc):
            return direction
    return Direction.STOP


class MazeEngine:
    """Lane 1: Authoritative maze, physics, Fog of War, ghosts, and item effects."""

    def __init__(self) -> None:
        self._layout: StaticMazeLayout | None = None
        self._config: GameConfig = GameConfig()
        self._rng: random.Random = random.Random(0)
        self._turn: int = 0
        self._coins: set[Position] = set()
        self._all_walkable_tiles: frozenset[Position] = frozenset()
        self._fog_table: dict[Position, frozenset[Position]] = {}
        self._neighbors: dict[Position, tuple[tuple[Direction, Position], ...]] = {}
        self._agent_order: tuple[str, ...] = ()
        self._agents: dict[str, _AgentRuntime] = {}
        self._ghosts: list[_GhostRuntime] = []
        self._last_events: tuple[GameEvent, ...] = ()
        self._pending_events: list[GameEvent] = []

    def reset(
        self,
        layout: StaticMazeLayout,
        config: GameConfig,
        agent_ids: Sequence[str],
        seed: int = 0,
    ) -> None:
        if not agent_ids:
            raise ValueError("agent_ids must not be empty")
        if len(set(agent_ids)) != len(agent_ids):
            raise ValueError("agent_ids must be unique")
        if config.initial_lives < 0:
            raise ValueError(f"initial_lives must be non-negative, got {config.initial_lives}")

        self._layout = layout
        self._config = config
        self._rng = random.Random(seed)
        self._turn = 0
        self._coins = set(layout.initial_coins)
        self._agent_order = tuple(agent_ids)

        walkable = frozenset(
            Position(r, c)
            for r in range(layout.height)
            for c in range(layout.width)
            if not layout.walls[r][c]
        )
        self._all_walkable_tiles = walkable

        self._neighbors = {
            pos: layout.walkable_neighbors(pos)
            for pos in walkable
        }
        radius = config.fog_radius
        height = layout.height
        width = layout.width
        walls = layout.walls
        fog_table: dict[Position, frozenset[Position]] = {}
        for pos in walkable:
            vis: list[Position] = []
            pr, pc = pos.row, pos.col
            for dr in range(-radius, radius + 1):
                rem = radius - abs(dr)
                r = pr + dr
                if not (0 <= r < height):
                    continue
                row_walls = walls[r]
                for dc in range(-rem, rem + 1):
                    c = pc + dc
                    if 0 <= c < width and not row_walls[c]:
                        vis.append(Position(r, c))
            fog_table[pos] = frozenset(vis)
        self._fog_table = fog_table

        spawns = layout.spawn_points
        if not spawns:
            ordered_walkable = sorted(walkable)
            if not ordered_walkable:
                raise ValueError("layout has no walkable tiles")
            spawns = tuple(ordered_walkable[: max(1, len(agent_ids))])

        self._agents = {}
        for idx, agent_id in enumerate(self._agent_order):
            spawn = spawns[idx % len(spawns)]
            runtime = _AgentRuntime(
                agent_id=agent_id,
                spawn_point=spawn,
                position=spawn,
                wallet=float(config.initial_wallet),
                lives=config.initial_lives,
                alive=config.initial_lives > 0,
            )
            self._update_agent_perception(runtime)
            self._agents[agent_id] = runtime

        ghost_spawns = layout.ghost_spawns
        if not ghost_spawns:
            center = Position(layout.height // 2, layout.width // 2)
            spawn_set = set(spawns)
            candidate_pool = [p for p in walkable if p not in spawn_set] or list(walkable)
            ordered = sorted(
                candidate_pool,
                key=lambda p: (p.manhattan_distance(center), p.row, p.col),
            )
            ghost_spawns = tuple(ordered[: min(2, len(ordered))])

        self._ghosts = [
            _GhostRuntime(
                ghost_id=f"ghost_{idx}",
                spawn_position=g_pos,
                position=g_pos,
            )
            for idx, g_pos in enumerate(ghost_spawns)
        ]

        start_event = GameEvent(
            event_type=EventType.MATCH_STARTED,
            turn=0,
            message=f"Match started on layout '{layout.layout_name}'",
            metadata={"layout": layout.layout_name, "seed": seed, "agents": tuple(agent_ids)},
        )
        self._last_events = (start_event,)
        self._pending_events = []

    def build_observation(
        self,
        agent_id: str,
        public_auction: PublicAuctionState | None,
        market_avg_price: float,
        last_auction_summary: PublicAuctionSummary | None = None,
    ) -> AgentObservation:
        layout = self._require_layout()
        agent = self._require_agent(agent_id)
        self._update_agent_perception(agent)

        sonar_active = agent.sonar_turns > 0
        visible_tiles = self._compute_visible_tiles(agent.position, sonar_active)
        visible_coins = frozenset(pos for pos in visible_tiles if pos in self._coins)

        visible_agents: list[VisibleAgentInfo] = []
        for other_id in self._agent_order:
            if other_id == agent_id:
                continue
            other = self._agents[other_id]
            if not other.alive:
                continue
            if sonar_active or agent.position.manhattan_distance(other.position) <= self._config.fog_radius:
                visible_agents.append(
                    VisibleAgentInfo(
                        agent_id=other.agent_id,
                        position=other.position,
                        alive=other.alive,
                        has_power_pellet=other.power_pellet_turns > 0,
                        has_shield=other.grace_shield_turns > 0,
                        is_emp_affected=other.emp_turns > 0,
                    )
                )

        any_power_pellet = self._any_living_power_pellet()
        visible_agent_id_set = {v.agent_id for v in visible_agents}
        visible_ghosts: list[VisibleGhostInfo] = []
        for ghost in self._ghosts:
            if sonar_active or ghost.position in visible_tiles:
                can_see_target = (
                    ghost.bribed_target_id is not None
                    and (
                        sonar_active
                        or ghost.bribed_target_id == agent_id
                        or ghost.bribed_target_id in visible_agent_id_set
                    )
                )
                bribed_target = (
                    ghost.bribed_target_id
                    if (
                        not any_power_pellet
                        and ghost.bribed_turns > 0
                        and can_see_target
                        and self._is_agent_alive(ghost.bribed_target_id)
                    )
                    else None
                )
                visible_ghosts.append(
                    VisibleGhostInfo(
                        ghost_id=ghost.ghost_id,
                        position=ghost.position,
                        frightened=any_power_pellet,
                        bribed_target_id=bribed_target,
                    )
                )

        legal_dirs: tuple[Direction, ...] = ()
        if agent.alive:
            legal_dirs = tuple(d for d, _ in layout.walkable_neighbors(agent.position)) + (Direction.STOP,)

        visibility_radius = (
            layout.width + layout.height if sonar_active else self._config.fog_radius
        )

        return AgentObservation(
            turn=self._turn,
            self_state=self._to_self_state(agent),
            static_layout=layout,
            visible_coins=visible_coins,
            visible_agents=tuple(visible_agents),
            visible_ghosts=tuple(visible_ghosts),
            explored_tiles=frozenset(agent.explored_tiles),
            visibility_radius=visibility_radius,
            sonar_active=sonar_active,
            public_auction=public_auction,
            market_avg_price=float(market_avg_price),
            recent_events=self._filter_events_for_agent(agent, visible_tiles, sonar_active),
            legal_directions=legal_dirs,
            remembered_coins=frozenset(agent.remembered_coins),
            last_auction_summary=last_auction_summary,
        )

    def apply_auction_item(
        self,
        winner_id: str,
        item_type: ItemType,
    ) -> tuple[GameEvent, ...]:
        self._require_layout()
        winner = self._require_agent(winner_id)
        if not winner.alive:
            return ()

        events: list[GameEvent] = []
        cfg = self._config

        if item_type is ItemType.POWER_PELLET:
            winner.power_pellet_turns = cfg.power_pellet_duration
            events.append(
                GameEvent(
                    event_type=EventType.ITEM_APPLIED,
                    turn=self._turn,
                    agent_id=winner_id,
                    message=f"{winner_id} activated POWER_PELLET for {cfg.power_pellet_duration} turns",
                    metadata={"item_type": item_type.value, "duration": cfg.power_pellet_duration},
                )
            )
        elif item_type is ItemType.EXTRA_LIFE:
            winner.lives += 1
            events.append(
                GameEvent(
                    event_type=EventType.ITEM_APPLIED,
                    turn=self._turn,
                    agent_id=winner_id,
                    message=f"{winner_id} gained EXTRA_LIFE (lives={winner.lives})",
                    metadata={"item_type": item_type.value, "lives": winner.lives},
                )
            )
        elif item_type is ItemType.SONAR_RADAR:
            winner.sonar_turns = cfg.sonar_radar_duration
            self._update_agent_perception(winner)
            events.append(
                GameEvent(
                    event_type=EventType.ITEM_APPLIED,
                    turn=self._turn,
                    agent_id=winner_id,
                    message=f"{winner_id} activated SONAR_RADAR for {cfg.sonar_radar_duration} turns",
                    metadata={"item_type": item_type.value, "duration": cfg.sonar_radar_duration},
                )
            )
        elif item_type is ItemType.GHOST_BRIBE:
            rivals = [
                self._agents[aid]
                for aid in self._agent_order
                if aid != winner_id and self._agents[aid].alive
            ]
            target_id: str | None = None
            ghost_id: str | None = None
            if rivals and self._ghosts:
                target = max(
                    rivals,
                    key=lambda a: (
                        compute_score(a.wallet, a.turns_survived, a.lives),
                        a.agent_id,
                    ),
                )
                # Ensure deterministic tie-break on smallest agent_id if scores are equal:
                best_score = compute_score(target.wallet, target.turns_survived, target.lives)
                target = min(
                    (a for a in rivals if compute_score(a.wallet, a.turns_survived, a.lives) == best_score),
                    key=lambda a: a.agent_id,
                )
                ghost = min(
                    self._ghosts,
                    key=lambda g: (g.position.manhattan_distance(winner.position), g.ghost_id),
                )
                ghost.bribed_target_id = target.agent_id
                ghost.bribed_turns = cfg.ghost_bribe_duration
                ghost.bribe_path = self._astar_grid(ghost.position, target.position)
                target_id = target.agent_id
                ghost_id = ghost.ghost_id

            events.append(
                GameEvent(
                    event_type=EventType.ITEM_APPLIED,
                    turn=self._turn,
                    agent_id=winner_id,
                    message=f"{winner_id} bribed ghost {ghost_id} toward {target_id}",
                    metadata={
                        "item_type": item_type.value,
                        "ghost_id": ghost_id,
                        "target_id": target_id,
                        "duration": cfg.ghost_bribe_duration,
                    },
                )
            )
        elif item_type is ItemType.EMP_SABOTAGE:
            affected: list[str] = []
            for aid in self._agent_order:
                if aid == winner_id:
                    continue
                other = self._agents[aid]
                if not other.alive:
                    continue
                if winner.position.manhattan_distance(other.position) <= cfg.emp_sabotage_radius:
                    other.emp_turns = cfg.emp_sabotage_duration
                    other.emp_source_id = winner_id
                    affected.append(aid)

            events.append(
                GameEvent(
                    event_type=EventType.ITEM_APPLIED,
                    turn=self._turn,
                    agent_id=winner_id,
                    message=f"{winner_id} triggered EMP_SABOTAGE hitting {affected}",
                    metadata={
                        "item_type": item_type.value,
                        "affected_agents": tuple(affected),
                        "radius": cfg.emp_sabotage_radius,
                        "duration": cfg.emp_sabotage_duration,
                    },
                )
            )

        self._pending_events.extend(events)
        return tuple(events)

    def step(self, actions: Mapping[str, Direction]) -> tuple[GameEvent, ...]:
        layout = self._require_layout()
        if self.is_game_over():
            return ()

        events: list[GameEvent] = []
        pacman_prev: dict[str, Position] = {}

        # 1. Move living Pacmen simultaneously (EMP inversion + 2nd-tick slowdown).
        for aid in self._agent_order:
            agent = self._agents[aid]
            if not agent.alive:
                continue
            pacman_prev[aid] = agent.position
            raw_dir = actions.get(aid, Direction.STOP)

            if agent.emp_turns > 0:
                effective_dir = raw_dir.opposite if (agent.emp_turns % 2 == 0) else Direction.STOP
            else:
                effective_dir = raw_dir

            candidate = agent.position.step(effective_dir)
            if not layout.is_wall(candidate):
                agent.position = candidate

        # 2. Resolve coin pickups with deterministic rotating tie-break.
        num_agents = len(self._agent_order)
        for offset in range(num_agents):
            idx = (self._turn + offset) % num_agents
            agent = self._agents[self._agent_order[idx]]
            if agent.alive and agent.position in self._coins:
                self._coins.remove(agent.position)
                agent.wallet = round(agent.wallet + self._config.coin_reward, 6)
                agent.coins_collected += 1
                events.append(
                    GameEvent(
                        event_type=EventType.COIN_COLLECTED,
                        turn=self._turn,
                        agent_id=agent.agent_id,
                        message=f"{agent.agent_id} collected coin at ({agent.position.row}, {agent.position.col})",
                        metadata={
                            "row": agent.position.row,
                            "col": agent.position.col,
                            "reward": self._config.coin_reward,
                        },
                    )
                )

        # 3. Move ghosts (scared half-cadence, bribed A*, or 1-ply Manhattan chase).
        ghost_prev = {g.ghost_id: g.position for g in self._ghosts}
        any_power_pellet = self._any_living_power_pellet()
        living_agents = [self._agents[aid] for aid in self._agent_order if self._agents[aid].alive]
        cfg = self._config
        extra_chase_step = (
            not any_power_pellet
            and bool(living_agents)
            and cfg.ghost_pressure_start_turn > 0
            and self._turn >= cfg.ghost_pressure_start_turn
            and (self._turn - cfg.ghost_pressure_start_turn) % max(1, cfg.ghost_pressure_interval) == 0
        )

        for ghost in self._ghosts:
            if ghost.bribed_target_id is not None and not self._is_agent_alive(ghost.bribed_target_id):
                ghost.bribed_target_id = None
                ghost.bribed_turns = 0
                ghost.bribe_path = ()

            if any_power_pellet:
                ghost.bribe_path = ()
                if living_agents and (self._turn % 2 == 0):
                    self._move_directional_ghost(ghost, living_agents, scared=True)
            elif ghost.bribed_turns > 0 and ghost.bribed_target_id is not None:
                target = self._agents[ghost.bribed_target_id]
                path = self._astar_grid(ghost.position, target.position)
                ghost.bribe_path = path
                if len(path) >= 2:
                    nxt = path[1]
                    ghost.last_dir = _direction_between(ghost.position, nxt)
                    ghost.position = nxt
            else:
                ghost.bribe_path = ()
                if living_agents:
                    self._move_directional_ghost(ghost, living_agents, scared=False)
                    if extra_chase_step:
                        g_init = ghost_prev[ghost.ghost_id]
                        hit_on_first = any(
                            a.position == ghost.position
                            or (pacman_prev[a.agent_id] == ghost.position and a.position == g_init)
                            for a in living_agents
                        )
                        if not hit_on_first:
                            self._move_directional_ghost(ghost, living_agents, scared=False)

        # 4. Resolve same-tile AND head-on edge-swap collisions simultaneously (two-phase).
        just_respawned: set[str] = set()
        ghost_pos_snap = {g.ghost_id: g.position for g in self._ghosts}
        ghost_prev_snap = dict(ghost_prev)
        eaten_ghost_ids: set[str] = set()

        # Phase 4a: Power-pellet ghost eating first using pre-teleport ghost positions.
        for aid in self._agent_order:
            agent = self._agents[aid]
            if not agent.alive or agent.power_pellet_turns <= 0:
                continue
            p_prev = pacman_prev[aid]
            for ghost in self._ghosts:
                if ghost.ghost_id in eaten_ghost_ids:
                    continue
                g_pos = ghost_pos_snap[ghost.ghost_id]
                g_prev = ghost_prev_snap[ghost.ghost_id]
                same_tile = agent.position == g_pos
                edge_swap = p_prev == g_pos and agent.position == g_prev
                if not (same_tile or edge_swap):
                    continue
                reward = self._config.power_pellet_ghost_reward
                agent.wallet = round(agent.wallet + reward, 6)
                agent.ghosts_eaten += 1
                eaten_ghost_ids.add(ghost.ghost_id)
                events.append(
                    GameEvent(
                        event_type=EventType.GHOST_EATEN,
                        turn=self._turn,
                        agent_id=aid,
                        message=f"{aid} ate {ghost.ghost_id} (+{reward} coins)",
                        metadata={"ghost_id": ghost.ghost_id, "reward": reward},
                    )
                )

        # Phase 4b: Non-pellet collisions only against non-eaten ghosts at pre-teleport positions.
        for aid in self._agent_order:
            agent = self._agents[aid]
            if not agent.alive or agent.power_pellet_turns > 0 or agent.grace_shield_turns > 0:
                continue
            p_prev = pacman_prev[aid]
            for ghost in self._ghosts:
                if ghost.ghost_id in eaten_ghost_ids:
                    continue
                g_pos = ghost_pos_snap[ghost.ghost_id]
                g_prev = ghost_prev_snap[ghost.ghost_id]
                same_tile = agent.position == g_pos
                edge_swap = p_prev == g_pos and agent.position == g_prev
                if not (same_tile or edge_swap):
                    continue

                agent.lives -= 1
                agent.deaths += 1
                if agent.lives > 0:
                    agent.position = agent.spawn_point
                    agent.grace_shield_turns = self._config.respawn_grace_turns
                    just_respawned.add(aid)
                    events.append(
                        GameEvent(
                            event_type=EventType.AGENT_RESPAWNED,
                            turn=self._turn,
                            agent_id=aid,
                            message=f"{aid} hit {ghost.ghost_id}, respawned (lives={agent.lives})",
                            metadata={
                                "ghost_id": ghost.ghost_id,
                                "lives": agent.lives,
                                "grace_shield_turns": agent.grace_shield_turns,
                            },
                        )
                    )
                else:
                    agent.alive = False
                    agent.grace_shield_turns = 0
                    agent.power_pellet_turns = 0
                    agent.sonar_turns = 0
                    agent.emp_turns = 0
                    agent.emp_source_id = None
                    events.append(
                        GameEvent(
                            event_type=EventType.AGENT_DIED,
                            turn=self._turn,
                            agent_id=aid,
                            message=f"{aid} was eliminated by {ghost.ghost_id}",
                            metadata={"ghost_id": ghost.ghost_id},
                        )
                    )
                break

        # Teleport all eaten ghosts after collision evaluation finishes.
        for ghost in self._ghosts:
            if ghost.ghost_id in eaten_ghost_ids:
                ghost.position = ghost.spawn_position
                ghost.last_dir = Direction.STOP
                ghost.bribed_turns = 0
                ghost.bribed_target_id = None
                ghost.bribe_path = ()

        # 5. Decrement timers, increment survival, update perception, advance turn.
        for aid in self._agent_order:
            agent = self._agents[aid]
            if not agent.alive:
                continue
            agent.turns_survived += 1
            if agent.power_pellet_turns > 0:
                agent.power_pellet_turns -= 1
            if agent.sonar_turns > 0:
                agent.sonar_turns -= 1
            if agent.emp_turns > 0:
                agent.emp_turns -= 1
                if agent.emp_turns == 0:
                    agent.emp_source_id = None
            if aid not in just_respawned and agent.grace_shield_turns > 0:
                agent.grace_shield_turns -= 1
            self._update_agent_perception(agent)

        for ghost in self._ghosts:
            if ghost.bribed_turns > 0:
                ghost.bribed_turns -= 1
                if ghost.bribed_turns == 0 or not self._is_agent_alive(ghost.bribed_target_id):
                    ghost.bribed_target_id = None
                    ghost.bribed_turns = 0
                    ghost.bribe_path = ()

        self._turn += 1
        events.append(
            GameEvent(
                event_type=EventType.TICK_COMPLETED,
                turn=self._turn,
                message=f"Tick {self._turn} completed",
                metadata={"remaining_coins": len(self._coins)},
            )
        )

        if self.is_game_over():
            events.append(
                GameEvent(
                    event_type=EventType.MATCH_ENDED,
                    turn=self._turn,
                    message=f"Match ended at turn {self._turn}",
                    metadata={"remaining_coins": len(self._coins)},
                )
            )

        combined = tuple(self._pending_events) + tuple(events)
        self._last_events = combined
        self._pending_events = []
        return tuple(events)

    def get_total_money_supply(self) -> float:
        return round(
            sum(a.wallet for a in self._agents.values() if a.alive),
            6,
        )

    def get_remaining_coins_count(self) -> int:
        return len(self._coins)

    def get_living_agent_wallets(self) -> MappingProxyType[str, float]:
        return MappingProxyType(
            {aid: self._agents[aid].wallet for aid in self._agent_order if self._agents[aid].alive}
        )

    def get_agent_states(self) -> tuple[SelfAgentState, ...]:
        return tuple(self._to_self_state(self._agents[aid]) for aid in self._agent_order)

    def get_ghost_snapshots(self) -> tuple[GhostTelemetrySnapshot, ...]:
        any_power_pellet = self._any_living_power_pellet()
        snapshots: list[GhostTelemetrySnapshot] = []
        for ghost in self._ghosts:
            bribed_active = (
                not any_power_pellet
                and ghost.bribed_turns > 0
                and self._is_agent_alive(ghost.bribed_target_id)
            )
            if any_power_pellet:
                mode = GhostMode.SCARED
            elif bribed_active:
                mode = GhostMode.BRIBED
            else:
                mode = GhostMode.CHASE

            snapshots.append(
                GhostTelemetrySnapshot(
                    ghost_id=ghost.ghost_id,
                    position=ghost.position,
                    mode=mode,
                    frightened=any_power_pellet,
                    bribed_target_id=ghost.bribed_target_id if bribed_active else None,
                    bribe_path=ghost.bribe_path if bribed_active else (),
                )
            )
        return tuple(snapshots)

    def is_game_over(self) -> bool:
        if not self._agents:
            return True
        if self._turn >= self._config.max_turns:
            return True
        return not any(agent.alive for agent in self._agents.values())

    # -------------------------------------------------------------------------
    # Extra helper methods for Arena / Telemetry
    # -------------------------------------------------------------------------

    def debit_wallet(self, agent_id: str, amount: float) -> bool:
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            raise TypeError(f"amount must be a real number, got {type(amount).__name__}")
        fval = float(amount)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"amount must be finite and non-negative, got {amount!r}")

        agent = self._agents.get(agent_id)
        if agent is None or not agent.alive:
            return False
        if agent.wallet + 1e-9 < fval:
            return False
        agent.wallet = max(0.0, round(agent.wallet - fval, 6))
        return True

    def get_turn(self) -> int:
        return self._turn

    def get_ghost_pressure_tier(self) -> int:
        cfg = self._config
        if cfg.ghost_pressure_start_turn <= 0 or self._turn < cfg.ghost_pressure_start_turn:
            return 0
        return 1 + (self._turn - cfg.ghost_pressure_start_turn) // max(1, cfg.ghost_pressure_interval)

    def apply_liquidity_tax(
        self,
        tax_by_agent: Mapping[str, float],
    ) -> tuple[GameEvent, ...]:
        self._require_layout()
        events: list[GameEvent] = []
        for aid in self._agent_order:
            if aid not in tax_by_agent:
                continue
            raw_tax = tax_by_agent[aid]
            if isinstance(raw_tax, bool) or not isinstance(raw_tax, (int, float)):
                raise TypeError(
                    f"tax for {aid!r} must be a real number, got {type(raw_tax).__name__}"
                )
            f_tax = float(raw_tax)
            if not math.isfinite(f_tax) or f_tax < 0.0:
                raise ValueError(
                    f"tax for {aid!r} must be finite and non-negative, got {raw_tax!r}"
                )
            agent = self._agents[aid]
            if not agent.alive or f_tax <= 0.0:
                continue
            actual_tax = min(agent.wallet, round(f_tax, 6))
            if actual_tax <= 0.0:
                continue
            agent.wallet = max(0.0, round(agent.wallet - actual_tax, 6))
            events.append(
                GameEvent(
                    event_type=EventType.LIQUIDITY_TAX_APPLIED,
                    turn=self._turn,
                    agent_id=aid,
                    message=f"{aid} paid liquidity tax {actual_tax}",
                    metadata={
                        "tax_amount": actual_tax,
                        "wallet_after": agent.wallet,
                    },
                )
            )
        self._pending_events.extend(events)
        return tuple(events)

    def get_agent_explored_tiles(self, agent_id: str) -> frozenset[Position]:
        return frozenset(self._require_agent(agent_id).explored_tiles)

    def get_agent_visible_tiles(self, agent_id: str) -> frozenset[Position]:
        agent = self._require_agent(agent_id)
        return self._compute_visible_tiles(agent.position, agent.sonar_turns > 0)

    def get_agent_stats(self, agent_id: str) -> dict[str, int]:
        agent = self._require_agent(agent_id)
        return {
            "coins_collected": agent.coins_collected,
            "ghosts_eaten": agent.ghosts_eaten,
            "deaths": agent.deaths,
        }

    def get_remaining_coins(self) -> frozenset[Position]:
        return frozenset(self._coins)

    # -------------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------------

    def _require_layout(self) -> StaticMazeLayout:
        if self._layout is None:
            raise RuntimeError("MazeEngine.reset() must be called before use")
        return self._layout

    def _require_agent(self, agent_id: str) -> _AgentRuntime:
        agent = self._agents.get(agent_id)
        if agent is None:
            raise KeyError(f"Unknown agent_id: {agent_id!r}")
        return agent

    def _is_agent_alive(self, agent_id: str | None) -> bool:
        if agent_id is None:
            return False
        agent = self._agents.get(agent_id)
        return agent is not None and agent.alive

    def _any_living_power_pellet(self) -> bool:
        return any(a.alive and a.power_pellet_turns > 0 for a in self._agents.values())

    def _compute_visible_tiles(
        self,
        origin: Position,
        sonar_active: bool,
    ) -> frozenset[Position]:
        if sonar_active:
            return self._all_walkable_tiles

        cached = self._fog_table.get(origin)
        if cached is not None:
            return cached

        layout = self._require_layout()
        radius = self._config.fog_radius
        visible: list[Position] = []
        for dr in range(-radius, radius + 1):
            rem = radius - abs(dr)
            r = origin.row + dr
            if not (0 <= r < layout.height):
                continue
            for dc in range(-rem, rem + 1):
                c = origin.col + dc
                if 0 <= c < layout.width and not layout.walls[r][c]:
                    visible.append(Position(r, c))
        return frozenset(visible)

    def _update_agent_perception(self, agent: _AgentRuntime) -> None:
        if not agent.alive:
            return
        visible_tiles = self._compute_visible_tiles(agent.position, agent.sonar_turns > 0)
        agent.explored_tiles.update(visible_tiles)
        visible_coins = {pos for pos in visible_tiles if pos in self._coins}
        agent.remembered_coins.difference_update(visible_tiles - visible_coins)
        agent.remembered_coins.update(visible_coins)

    def _move_directional_ghost(
        self,
        ghost: _GhostRuntime,
        living_agents: list[_AgentRuntime],
        *,
        scared: bool,
    ) -> None:
        layout = self._require_layout()
        neighbors = self._neighbors.get(ghost.position)
        if neighbors is None:
            neighbors = layout.walkable_neighbors(ghost.position)
        if not neighbors:
            return

        if scared:
            pellet_holders = [a for a in living_agents if a.power_pellet_turns > 0]
            pool = pellet_holders if pellet_holders else living_agents
            target = min(
                pool,
                key=lambda a: (ghost.position.manhattan_distance(a.position), a.agent_id),
            )
            best_dir, best_pos = max(
                neighbors,
                key=lambda item: (
                    item[1].manhattan_distance(target.position),
                    1 if (ghost.last_dir != Direction.STOP and item[0] != ghost.last_dir.opposite) else 0,
                    -item[1].row,
                    -item[1].col,
                ),
            )
        else:
            target = min(
                living_agents,
                key=lambda a: (ghost.position.manhattan_distance(a.position), a.agent_id),
            )
            best_dir, best_pos = min(
                neighbors,
                key=lambda item: (
                    item[1].manhattan_distance(target.position),
                    0 if (ghost.last_dir != Direction.STOP and item[0] != ghost.last_dir.opposite) else 1,
                    item[1].row,
                    item[1].col,
                ),
            )

        ghost.last_dir = best_dir
        ghost.position = best_pos

    def _astar_grid(self, start: Position, goal: Position) -> tuple[Position, ...]:
        layout = self._require_layout()
        if layout.is_wall(start) or layout.is_wall(goal):
            return ()
        if start == goal:
            return (start,)

        g_score: dict[Position, int] = {start: 0}
        parent: dict[Position, Position | None] = {start: None}
        closed: set[Position] = set()
        h0 = start.manhattan_distance(goal)
        heap: list[tuple[int, int, Position]] = [(h0, h0, start)]

        while heap:
            _, _, curr = heapq.heappop(heap)
            if curr in closed:
                continue
            if curr == goal:
                path: list[Position] = []
                node: Position | None = goal
                while node is not None:
                    path.append(node)
                    node = parent[node]
                path.reverse()
                return tuple(path)

            closed.add(curr)
            curr_g = g_score[curr]
            neighbors = self._neighbors.get(curr)
            if neighbors is None:
                neighbors = layout.walkable_neighbors(curr)
            for _, nxt in neighbors:
                if nxt in closed:
                    continue
                tentative_g = curr_g + 1
                prev_g = g_score.get(nxt)
                if prev_g is None or tentative_g < prev_g:
                    g_score[nxt] = tentative_g
                    parent[nxt] = curr
                    h = nxt.manhattan_distance(goal)
                    heapq.heappush(heap, (tentative_g + h, h, nxt))

        return ()

    def _to_self_state(self, agent: _AgentRuntime) -> SelfAgentState:
        effects: list[ActiveEffect] = []
        if agent.power_pellet_turns > 0:
            effects.append(
                ActiveEffect(EffectType.POWER_PELLET, agent.power_pellet_turns, agent.agent_id)
            )
        if agent.sonar_turns > 0:
            effects.append(
                ActiveEffect(EffectType.SONAR_RADAR, agent.sonar_turns, agent.agent_id)
            )
        if agent.grace_shield_turns > 0:
            effects.append(
                ActiveEffect(EffectType.GRACE_SHIELD, agent.grace_shield_turns, agent.agent_id)
            )
        if agent.emp_turns > 0:
            effects.append(
                ActiveEffect(
                    EffectType.EMP_SABOTAGE,
                    agent.emp_turns,
                    agent.emp_source_id or "",
                    agent.agent_id,
                )
            )
        return SelfAgentState(
            agent_id=agent.agent_id,
            position=agent.position,
            wallet=agent.wallet,
            lives=agent.lives,
            grace_shield_turns=agent.grace_shield_turns,
            power_pellet_turns=agent.power_pellet_turns,
            sonar_turns=agent.sonar_turns,
            emp_turns=agent.emp_turns,
            turns_survived=agent.turns_survived,
            alive=agent.alive,
            active_effects=tuple(effects),
        )

    def _filter_events_for_agent(
        self,
        observer: _AgentRuntime,
        visible_tiles: frozenset[Position],
        sonar_active: bool,
    ) -> tuple[GameEvent, ...]:
        """Sanitize recent events to preserve Fog of War and rival privacy."""
        raw_events = self._last_events + tuple(self._pending_events)
        if not raw_events:
            return ()

        visible_agent_ids = {
            aid
            for aid in self._agent_order
            if aid == observer.agent_id
            or (
                self._agents[aid].alive
                and (sonar_active or self._agents[aid].position in visible_tiles)
            )
        }
        visible_ghost_ids = {
            g.ghost_id
            for g in self._ghosts
            if sonar_active or g.position in visible_tiles
        }

        filtered: list[GameEvent] = []
        for ev in raw_events:
            eid = ev.agent_id
            meta = ev.metadata
            if eid is None:
                if ev.event_type is EventType.MATCH_STARTED:
                    filtered.append(
                        GameEvent(
                            event_type=ev.event_type,
                            turn=ev.turn,
                            message=ev.message,
                            metadata={
                                "layout": meta.get("layout", ""),
                                "agents": tuple(meta.get("agents", ())),
                            },
                        )
                    )
                elif ev.event_type in (EventType.TICK_COMPLETED, EventType.MATCH_ENDED):
                    if sonar_active:
                        filtered.append(ev)
                    else:
                        filtered.append(
                            GameEvent(
                                event_type=ev.event_type,
                                turn=ev.turn,
                                message=ev.message,
                            )
                        )
                elif ev.event_type is EventType.LIQUIDITY_TAX_APPLIED:
                    continue
                else:
                    filtered.append(ev)
                continue

            is_self = eid == observer.agent_id

            if ev.event_type is EventType.COIN_COLLECTED:
                row = meta.get("row")
                col = meta.get("col")
                pos = Position(int(row), int(col)) if row is not None and col is not None else None
                if not is_self and not (sonar_active or (pos is not None and pos in visible_tiles)):
                    continue
                if is_self:
                    filtered.append(ev)
                else:
                    filtered.append(
                        GameEvent(
                            event_type=ev.event_type,
                            turn=ev.turn,
                            agent_id=eid,
                            message=f"{eid} collected coin",
                            metadata={"row": row, "col": col},
                        )
                    )
            elif ev.event_type is EventType.ITEM_APPLIED:
                item_name = str(meta.get("item_type", ""))
                if item_name == ItemType.EMP_SABOTAGE.value:
                    affected = list(meta.get("affected_agents", ()))
                    observer_hit = observer.agent_id in affected
                    if not is_self and not observer_hit and eid not in visible_agent_ids:
                        continue
                    safe_affected = [aid for aid in affected if aid in visible_agent_ids]
                    filtered.append(
                        GameEvent(
                            event_type=ev.event_type,
                            turn=ev.turn,
                            agent_id=eid,
                            message=f"{eid} triggered EMP_SABOTAGE",
                            metadata={
                                "item_type": item_name,
                                "affected_agents": tuple(safe_affected),
                                "duration": meta.get("duration", 0),
                            },
                        )
                    )
                elif item_name == ItemType.GHOST_BRIBE.value:
                    if not is_self and eid not in visible_agent_ids:
                        continue
                    g_id = meta.get("ghost_id")
                    t_id = meta.get("target_id")
                    safe_meta: dict[str, Any] = {
                        "item_type": item_name,
                        "duration": meta.get("duration", 0),
                    }
                    if g_id in visible_ghost_ids:
                        safe_meta["ghost_id"] = g_id
                    if t_id in visible_agent_ids:
                        safe_meta["target_id"] = t_id
                    filtered.append(
                        GameEvent(
                            event_type=ev.event_type,
                            turn=ev.turn,
                            agent_id=eid,
                            message=f"{eid} used GHOST_BRIBE",
                            metadata=safe_meta,
                        )
                    )
                elif item_name == ItemType.EXTRA_LIFE.value:
                    if not is_self and eid not in visible_agent_ids:
                        continue
                    if is_self:
                        filtered.append(ev)
                    else:
                        filtered.append(
                            GameEvent(
                                event_type=ev.event_type,
                                turn=ev.turn,
                                agent_id=eid,
                                message=f"{eid} gained EXTRA_LIFE",
                                metadata={"item_type": item_name},
                            )
                        )
                else:
                    if not is_self and eid not in visible_agent_ids:
                        continue
                    filtered.append(ev)
            elif ev.event_type in (
                EventType.AGENT_RESPAWNED,
                EventType.AGENT_DIED,
                EventType.GHOST_EATEN,
            ):
                if is_self:
                    filtered.append(ev)
                    continue
                g_id = meta.get("ghost_id")
                if ev.event_type is EventType.GHOST_EATEN:
                    if eid not in visible_agent_ids:
                        continue
                elif eid not in visible_agent_ids and g_id not in visible_ghost_ids:
                    continue
                safe_meta = {}
                if g_id in visible_ghost_ids:
                    safe_meta["ghost_id"] = g_id
                filtered.append(
                    GameEvent(
                        event_type=ev.event_type,
                        turn=ev.turn,
                        agent_id=eid,
                        message=f"{eid} {ev.event_type.value.lower()}",
                        metadata=safe_meta,
                    )
                )
            elif ev.event_type is EventType.LIQUIDITY_TAX_APPLIED:
                if is_self:
                    filtered.append(ev)
            else:
                if is_self or eid in visible_agent_ids:
                    filtered.append(ev)

        return tuple(filtered)
