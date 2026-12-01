"""Shared immutable contracts, enums, protocols, and serializers for Cyber-Arena.

This module uses Python 3.11+ standard library only and serves as the sole
shared dependency imported across isolated vertical lanes (`engine/`, `market/`,
`brain/`, `telemetry/`, `agents/`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Any, Protocol, TypeVar, runtime_checkable

_K = TypeVar("_K")
_V = TypeVar("_V")
_T = TypeVar("_T")


_EMPTY_MAPPING: MappingProxyType[Any, Any] = MappingProxyType({})


def _freeze_value(value: Any) -> Any:
    """Recursively convert mutable nested containers into immutable equivalents."""
    if isinstance(value, MappingProxyType) and not value:
        return _EMPTY_MAPPING
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)
    return value


def _freeze_mapping(mapping: Mapping[_K, _V] | None) -> MappingProxyType[_K, _V]:
    """Return an isolated read-only proxy backed by a fresh recursively frozen dict copy."""
    if mapping is None or len(mapping) == 0:
        return _EMPTY_MAPPING
    return MappingProxyType({k: _freeze_value(v) for k, v in mapping.items()})


def _freeze_tuple(items: Iterable[_T] | None) -> tuple[_T, ...]:
    """Return an immutable tuple from any iterable."""
    if items is None:
        return ()
    if isinstance(items, tuple):
        return items
    return tuple(items)


def _freeze_set(items: Iterable[_T] | None) -> frozenset[_T]:
    """Return an immutable frozenset from any iterable."""
    if items is None:
        return frozenset()
    if isinstance(items, frozenset):
        return items
    return frozenset(items)


def _validate_non_negative_number(name: str, value: int | float) -> float:
    """Reject booleans, NaN, Inf, and negative values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if fval < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return fval


# =============================================================================
# Enumerations (StrEnum for Python 3.11+ & deterministic JSON)
# =============================================================================


class Direction(StrEnum):
    NORTH = "NORTH"
    SOUTH = "SOUTH"
    EAST = "EAST"
    WEST = "WEST"
    STOP = "STOP"

    @property
    def delta(self) -> tuple[int, int]:
        """Discrete (d_row, d_col) step in top-left origin coordinates."""
        return _DIRECTION_DELTAS[self]

    @property
    def opposite(self) -> Direction:
        """Return the inverse cardinal direction (used by EMP inversion & ghosts)."""
        return _DIRECTION_OPPOSITES[self]


_DIRECTION_DELTAS: dict[Direction, tuple[int, int]] = {
    Direction.NORTH: (-1, 0),
    Direction.SOUTH: (1, 0),
    Direction.EAST: (0, 1),
    Direction.WEST: (0, -1),
    Direction.STOP: (0, 0),
}

_DIRECTION_OPPOSITES: dict[Direction, Direction] = {
    Direction.NORTH: Direction.SOUTH,
    Direction.SOUTH: Direction.NORTH,
    Direction.EAST: Direction.WEST,
    Direction.WEST: Direction.EAST,
    Direction.STOP: Direction.STOP,
}


class TileType(StrEnum):
    WALL = "WALL"
    EMPTY = "EMPTY"
    COIN = "COIN"
    SPAWN_PACMAN = "SPAWN_PACMAN"
    SPAWN_GHOST = "SPAWN_GHOST"


class ItemType(StrEnum):
    POWER_PELLET = "POWER_PELLET"
    EXTRA_LIFE = "EXTRA_LIFE"
    SONAR_RADAR = "SONAR_RADAR"
    GHOST_BRIBE = "GHOST_BRIBE"
    EMP_SABOTAGE = "EMP_SABOTAGE"


class ItemCategory(StrEnum):
    SURVIVAL = "SURVIVAL"
    OFFENSIVE = "OFFENSIVE"
    INFO = "INFO"
    NONE = "NONE"


class AuctionType(StrEnum):
    VICKREY = "VICKREY"
    DUTCH = "DUTCH"


class AuctionStatus(StrEnum):
    OPEN = "OPEN"
    CLEARED = "CLEARED"
    EXPIRED = "EXPIRED"


class AuctionTrigger(StrEnum):
    PERIODIC = "PERIODIC"
    EMERGENCY = "EMERGENCY"


class DecisionClass(StrEnum):
    AGGRESSIVE_BID = "AGGRESSIVE_BID"
    CONSERVATIVE_BID = "CONSERVATIVE_BID"
    FLEE_MINIMAX = "FLEE_MINIMAX"
    HUNT_POWER = "HUNT_POWER"
    EXPLORE_ASTAR = "EXPLORE_ASTAR"


class GhostDistanceBucket(StrEnum):
    CRITICAL = "CRITICAL"  # d <= 3
    NEAR = "NEAR"          # 3 < d <= 6
    SAFE = "SAFE"          # d > 6 or none visible


class LifeStatusBucket(StrEnum):
    LOW = "LOW"            # lives <= 1
    HEALTHY = "HEALTHY"    # lives > 1


class WealthTierBucket(StrEnum):
    POOR = "POOR"
    MEDIUM = "MEDIUM"
    RICH = "RICH"


class FogUncertaintyBucket(StrEnum):
    HIGH = "HIGH"
    LOW = "LOW"


class FeatureName(StrEnum):
    GHOST_DISTANCE = "ghost_distance"
    LIFE_STATUS = "life_status"
    WEALTH_TIER = "wealth_tier"
    AUCTION_ITEM_TYPE = "auction_item_type"
    FOG_UNCERTAINTY = "fog_uncertainty"


class BehaviorProfile(StrEnum):
    PREDATOR = "PREDATOR"
    SPECULATOR = "SPECULATOR"
    SURVIVOR = "SURVIVOR"
    BALANCED = "BALANCED"


class EffectType(StrEnum):
    POWER_PELLET = "POWER_PELLET"
    SONAR_RADAR = "SONAR_RADAR"
    GHOST_BRIBE = "GHOST_BRIBE"
    EMP_SABOTAGE = "EMP_SABOTAGE"
    GRACE_SHIELD = "GRACE_SHIELD"


class EventType(StrEnum):
    MATCH_STARTED = "MATCH_STARTED"
    TICK_COMPLETED = "TICK_COMPLETED"
    COIN_COLLECTED = "COIN_COLLECTED"
    AGENT_DIED = "AGENT_DIED"
    AGENT_RESPAWNED = "AGENT_RESPAWNED"
    GHOST_EATEN = "GHOST_EATEN"
    AUCTION_OPENED = "AUCTION_OPENED"
    AUCTION_CLEARED = "AUCTION_CLEARED"
    ITEM_APPLIED = "ITEM_APPLIED"
    MATCH_ENDED = "MATCH_ENDED"


class GhostMode(StrEnum):
    CHASE = "CHASE"
    SCARED = "SCARED"
    BRIBED = "BRIBED"


class SearchAlgorithm(StrEnum):
    BFS = "BFS"
    DFS = "DFS"
    ASTAR = "ASTAR"
    MINIMAX_AB = "MINIMAX_AB"
    NONE = "NONE"


# =============================================================================
# Item Catalog & Configuration
# =============================================================================


@dataclass(frozen=True, slots=True)
class ItemSpec:
    item_type: ItemType
    category: ItemCategory
    base_price: float
    duration_turns: int = 0
    radius: int = 0
    bounty_coins: int = 0


ITEM_CATEGORY_MAP: MappingProxyType[ItemType, ItemCategory] = MappingProxyType(
    {
        ItemType.POWER_PELLET: ItemCategory.OFFENSIVE,
        ItemType.EXTRA_LIFE: ItemCategory.SURVIVAL,
        ItemType.SONAR_RADAR: ItemCategory.INFO,
        ItemType.GHOST_BRIBE: ItemCategory.OFFENSIVE,
        ItemType.EMP_SABOTAGE: ItemCategory.OFFENSIVE,
    }
)

ITEM_CATALOG: MappingProxyType[ItemType, ItemSpec] = MappingProxyType(
    {
        ItemType.POWER_PELLET: ItemSpec(
            item_type=ItemType.POWER_PELLET,
            category=ItemCategory.OFFENSIVE,
            base_price=30.0,
            duration_turns=15,
            bounty_coins=25,
        ),
        ItemType.EXTRA_LIFE: ItemSpec(
            item_type=ItemType.EXTRA_LIFE,
            category=ItemCategory.SURVIVAL,
            base_price=45.0,
        ),
        ItemType.SONAR_RADAR: ItemSpec(
            item_type=ItemType.SONAR_RADAR,
            category=ItemCategory.INFO,
            base_price=22.0,
            duration_turns=15,
        ),
        ItemType.GHOST_BRIBE: ItemSpec(
            item_type=ItemType.GHOST_BRIBE,
            category=ItemCategory.OFFENSIVE,
            base_price=35.0,
            duration_turns=12,
        ),
        ItemType.EMP_SABOTAGE: ItemSpec(
            item_type=ItemType.EMP_SABOTAGE,
            category=ItemCategory.OFFENSIVE,
            base_price=30.0,
            duration_turns=4,
            radius=5,
        ),
    }
)


@dataclass(frozen=True, slots=True)
class GameConfig:
    num_agents: int = 4
    fog_radius: int = 4
    initial_lives: int = 3
    low_life_threshold: int = 1
    respawn_grace_turns: int = 3
    minimax_trigger_distance: int = 3
    minimax_depth: int = 4
    auction_interval: int = 30
    power_pellet_duration: int = 15
    power_pellet_ghost_reward: int = 25
    sonar_radar_duration: int = 15
    ghost_bribe_duration: int = 12
    emp_sabotage_duration: int = 4
    emp_sabotage_radius: int = 5
    score_turn_weight: float = 0.3
    score_life_weight: float = 10.0
    initial_wallet: float = 30.0
    coin_reward: float = 5.0
    max_turns: int = 300
    vickrey_window_ticks: int = 1
    dutch_duration_ticks: int = 5
    emergency_low_life_agents: int = 2
    emergency_cooldown_turns: int = 8
    baseline_money_supply: float = 120.0
    inflation_alpha: float = 0.5
    roi_window_turns: int = 10


# =============================================================================
# Core Spatial & Static Maze Value Types
# =============================================================================


@dataclass(frozen=True, slots=True, order=True)
class Position:
    """Discrete top-left grid coordinate (row=0 at top, col=0 at left)."""

    row: int
    col: int

    def manhattan_distance(self, other: Position) -> int:
        return abs(self.row - other.row) + abs(self.col - other.col)

    def step(self, direction: Direction) -> Position:
        dr, dc = direction.delta
        return Position(self.row + dr, self.col + dc)


@dataclass(frozen=True, slots=True)
class StaticMazeLayout:
    """Immutable static wall layout visible to all agents regardless of Fog of War."""

    width: int
    height: int
    walls: tuple[tuple[bool, ...], ...]
    spawn_points: tuple[Position, ...]
    ghost_spawns: tuple[Position, ...]
    layout_name: str = "cyber_arena"
    initial_coins: frozenset[Position] = frozenset()
    total_walkable_tiles: int = 0

    def __post_init__(self) -> None:
        if not (
            isinstance(self.walls, tuple)
            and all(isinstance(r, tuple) for r in self.walls)
        ):
            object.__setattr__(
                self,
                "walls",
                tuple(tuple(bool(cell) for cell in r) for r in self.walls),
            )
        object.__setattr__(self, "spawn_points", _freeze_tuple(self.spawn_points))
        object.__setattr__(self, "ghost_spawns", _freeze_tuple(self.ghost_spawns))
        object.__setattr__(self, "initial_coins", _freeze_set(self.initial_coins))
        if self.total_walkable_tiles == 0 and self.walls:
            walkable = sum(
                1 for row in self.walls for is_w in row if not is_w
            )
            object.__setattr__(self, "total_walkable_tiles", walkable)

    def in_bounds(self, pos: Position) -> bool:
        return 0 <= pos.row < self.height and 0 <= pos.col < self.width

    def is_wall(self, pos: Position) -> bool:
        if not self.in_bounds(pos):
            return True
        return self.walls[pos.row][pos.col]

    def walkable_neighbors(self, pos: Position) -> tuple[tuple[Direction, Position], ...]:
        neighbors: list[tuple[Direction, Position]] = []
        for direction in (Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST):
            nxt = pos.step(direction)
            if not self.is_wall(nxt):
                neighbors.append((direction, nxt))
        return tuple(neighbors)


# =============================================================================
# Sanitized Agent Observation & Anti-Cheat Contracts
# =============================================================================


@dataclass(frozen=True, slots=True)
class VisibleAgentInfo:
    """Sanitized rival view; omits wallet, sealed bids, lives, and brain internals."""

    agent_id: str
    position: Position
    alive: bool
    has_power_pellet: bool
    has_shield: bool
    is_emp_affected: bool


@dataclass(frozen=True, slots=True)
class VisibleGhostInfo:
    ghost_id: str
    position: Position
    frightened: bool
    bribed_target_id: str | None = None


@dataclass(frozen=True, slots=True)
class ActiveEffect:
    effect_type: EffectType
    remaining_turns: int
    source_agent_id: str
    target_agent_id: str | None = None


@dataclass(frozen=True, slots=True)
class AuctionLot:
    auction_id: str
    auction_type: AuctionType
    item_type: ItemType
    item_category: ItemCategory
    reserve_price: float
    current_price: float
    ticks_remaining: int
    inflation_multiplier: float
    status: AuctionStatus
    trigger: AuctionTrigger = AuctionTrigger.PERIODIC
    open_turn: int = 0


@dataclass(frozen=True, slots=True)
class PublicAuctionState:
    """Public auction state exposed to agents; never includes rival sealed bids or wallets."""

    auction_id: str
    auction_type: AuctionType
    item_type: ItemType
    item_category: ItemCategory
    reserve_price: float
    current_price: float
    ticks_remaining: int
    inflation_multiplier: float
    status: AuctionStatus


@dataclass(frozen=True, slots=True)
class PublicAuctionSummary:
    """Publicly broadcast auction clearing summary; omits losing sealed bids."""

    auction_id: str
    auction_type: AuctionType
    item_type: ItemType
    winner_id: str | None
    clearing_price: float
    resolved_turn: int


@dataclass(frozen=True, slots=True)
class SelfAgentState:
    agent_id: str
    position: Position
    wallet: float
    lives: int
    grace_shield_turns: int
    power_pellet_turns: int
    sonar_turns: int
    emp_turns: int
    turns_survived: int
    alive: bool
    active_effects: tuple[ActiveEffect, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "active_effects", _freeze_tuple(self.active_effects))


@dataclass(frozen=True, slots=True)
class GameEvent:
    event_type: EventType
    turn: int
    agent_id: str | None = None
    message: str = ""
    metadata: MappingProxyType[str, Any] = _EMPTY_MAPPING

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class AgentObservation:
    """Anti-cheat filtered perception packet for one Pacman agent on turn T."""

    turn: int
    self_state: SelfAgentState
    static_layout: StaticMazeLayout
    visible_coins: frozenset[Position]
    visible_agents: tuple[VisibleAgentInfo, ...]
    visible_ghosts: tuple[VisibleGhostInfo, ...]
    explored_tiles: frozenset[Position]
    visibility_radius: int
    sonar_active: bool
    public_auction: PublicAuctionState | None
    market_avg_price: float
    recent_events: tuple[GameEvent, ...] = ()
    legal_directions: tuple[Direction, ...] = ()
    remembered_coins: frozenset[Position] = frozenset()
    last_auction_summary: PublicAuctionSummary | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "visible_coins", _freeze_set(self.visible_coins))
        object.__setattr__(self, "visible_agents", _freeze_tuple(self.visible_agents))
        object.__setattr__(self, "visible_ghosts", _freeze_tuple(self.visible_ghosts))
        object.__setattr__(self, "explored_tiles", _freeze_set(self.explored_tiles))
        object.__setattr__(self, "recent_events", _freeze_tuple(self.recent_events))
        object.__setattr__(self, "legal_directions", _freeze_tuple(self.legal_directions))
        object.__setattr__(self, "remembered_coins", _freeze_set(self.remembered_coins))


# =============================================================================
# Market Bid & Clearing Contracts
# =============================================================================


@dataclass(frozen=True, slots=True)
class Bid:
    agent_id: str
    auction_id: str
    amount: float
    accept_dutch: bool = False

    def __post_init__(self) -> None:
        validated = _validate_non_negative_number("bid amount", self.amount)
        object.__setattr__(self, "amount", validated)


@dataclass(frozen=True, slots=True)
class AuctionResult:
    """Internal/telemetry auction settlement record (never exposed directly in AgentObservation)."""

    auction_id: str
    auction_type: AuctionType
    item_type: ItemType
    winner_id: str | None
    clearing_price: float
    winning_bid: float
    second_price: float | None
    all_bids_count: int
    resolved_turn: int
    bids: tuple[Bid, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "bids", _freeze_tuple(self.bids))

    def to_public_summary(self) -> PublicAuctionSummary:
        return PublicAuctionSummary(
            auction_id=self.auction_id,
            auction_type=self.auction_type,
            item_type=self.item_type,
            winner_id=self.winner_id,
            clearing_price=self.clearing_price,
            resolved_turn=self.resolved_turn,
        )


# =============================================================================
# Brain, ID3 Decision Trace & Agent Action Contracts
# =============================================================================


@dataclass(frozen=True, slots=True)
class FeatureVector:
    ghost_distance: GhostDistanceBucket
    life_status: LifeStatusBucket
    wealth_tier: WealthTierBucket
    auction_item_type: ItemCategory
    fog_uncertainty: FogUncertaintyBucket

    def get(self, feature: FeatureName) -> str:
        if feature is FeatureName.GHOST_DISTANCE:
            return self.ghost_distance.value
        if feature is FeatureName.LIFE_STATUS:
            return self.life_status.value
        if feature is FeatureName.WEALTH_TIER:
            return self.wealth_tier.value
        if feature is FeatureName.AUCTION_ITEM_TYPE:
            return self.auction_item_type.value
        return self.fog_uncertainty.value

    def to_dict(self) -> dict[str, str]:
        return {
            FeatureName.GHOST_DISTANCE.value: self.ghost_distance.value,
            FeatureName.LIFE_STATUS.value: self.life_status.value,
            FeatureName.WEALTH_TIER.value: self.wealth_tier.value,
            FeatureName.AUCTION_ITEM_TYPE.value: self.auction_item_type.value,
            FeatureName.FOG_UNCERTAINTY.value: self.fog_uncertainty.value,
        }


@dataclass(frozen=True, slots=True)
class DecisionStepTrace:
    node_id: int
    attribute: str
    observed_value: str | int | float
    branch_taken: str
    entropy: float
    samples: int
    info_gain: float = 0.0
    operator: str = "=="
    split_value: str | int | float = ""


@dataclass(frozen=True, slots=True)
class ID3DecisionTrace:
    tree_id: str
    generation: int
    profile: BehaviorProfile
    features: FeatureVector
    steps: tuple[DecisionStepTrace, ...]
    predicted_class: DecisionClass
    confidence: float
    leaf_distribution: MappingProxyType[str, int] = _EMPTY_MAPPING

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", _freeze_tuple(self.steps))
        object.__setattr__(self, "leaf_distribution", _freeze_mapping(self.leaf_distribution))


@dataclass(frozen=True, slots=True)
class AgentAction:
    move: Direction
    bid: Bid | None = None
    planned_path: tuple[Position, ...] = ()
    decision_class: DecisionClass = DecisionClass.EXPLORE_ASTAR
    id3_trace: ID3DecisionTrace | None = None
    algorithm_used: str = SearchAlgorithm.NONE.value

    def __post_init__(self) -> None:
        object.__setattr__(self, "planned_path", _freeze_tuple(self.planned_path))


# =============================================================================
# Telemetry & Evolution Contracts
# =============================================================================


@dataclass(frozen=True, slots=True)
class AgentTelemetrySnapshot:
    agent_id: str
    profile: BehaviorProfile
    position: Position
    alive: bool
    wallet: float
    lives: int
    turns_survived: int
    score: float
    grace_shield_turns: int
    power_pellet_turns: int
    sonar_turns: int
    emp_turns: int
    move: Direction
    planned_path: tuple[Position, ...] = ()
    decision_class: DecisionClass = DecisionClass.EXPLORE_ASTAR
    id3_trace: ID3DecisionTrace | None = None
    explored_count: int = 0
    visible_tiles: frozenset[Position] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "planned_path", _freeze_tuple(self.planned_path))
        object.__setattr__(self, "visible_tiles", _freeze_set(self.visible_tiles))


@dataclass(frozen=True, slots=True)
class GhostTelemetrySnapshot:
    ghost_id: str
    position: Position
    mode: GhostMode
    frightened: bool
    bribed_target_id: str | None = None
    bribe_path: tuple[Position, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "bribe_path", _freeze_tuple(self.bribe_path))


@dataclass(frozen=True, slots=True)
class AuctionOrderBook:
    auction_id: str
    auction_type: AuctionType
    item_type: ItemType
    reserve_price: float
    current_price: float
    status: AuctionStatus
    bids: tuple[Bid, ...] = ()
    result: AuctionResult | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bids", _freeze_tuple(self.bids))


@dataclass(frozen=True, slots=True)
class TelemetryTick:
    match_id: str
    turn: int
    total_money_supply: float
    remaining_coins: int
    agents: tuple[AgentTelemetrySnapshot, ...]
    ghosts: tuple[GhostTelemetrySnapshot, ...]
    auction_order_book: AuctionOrderBook | None = None
    events: tuple[GameEvent, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "agents", _freeze_tuple(self.agents))
        object.__setattr__(self, "ghosts", _freeze_tuple(self.ghosts))
        object.__setattr__(self, "events", _freeze_tuple(self.events))


@dataclass(frozen=True, slots=True)
class DecisionLogRecord:
    match_id: str
    generation: int
    turn: int
    agent_id: str
    profile: BehaviorProfile
    features: FeatureVector
    original_decision: DecisionClass
    adjusted_decision: DecisionClass
    was_relabeled: bool
    pre_score: float
    post_score: float
    realized_roi: float
    item_type: ItemType | None = None
    clearing_price: float = 0.0


@dataclass(frozen=True, slots=True)
class AgentMatchStanding:
    rank: int
    agent_id: str
    profile: BehaviorProfile
    final_wallet: float
    turns_survived: int
    remaining_lives: int
    final_score: float
    coins_collected: int = 0
    ghosts_eaten: int = 0
    auctions_won: int = 0
    total_spent: float = 0.0


@dataclass(frozen=True, slots=True)
class MatchSummary:
    match_id: str
    generation: int
    seed: int
    layout_name: str
    total_turns: int
    winner_id: str
    top_quartile_agent_ids: tuple[str, ...]
    standings: tuple[AgentMatchStanding, ...]
    auction_history: tuple[AuctionResult, ...] = ()
    duration_ms: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "top_quartile_agent_ids", _freeze_tuple(self.top_quartile_agent_ids)
        )
        object.__setattr__(self, "standings", _freeze_tuple(self.standings))
        object.__setattr__(self, "auction_history", _freeze_tuple(self.auction_history))


# =============================================================================
# Cross-Lane Boundary Protocols
# =============================================================================


@runtime_checkable
class PathPlannerProtocol(Protocol):
    """Observation-scoped search & Minimax advisor (never holds hidden world state)."""

    def bfs_explore(
        self,
        observation: AgentObservation,
    ) -> tuple[Direction, tuple[Position, ...]]: ...

    def dfs_explore(
        self,
        observation: AgentObservation,
    ) -> tuple[Direction, tuple[Position, ...]]: ...

    def astar_path(
        self,
        observation: AgentObservation,
        goal: Position,
    ) -> tuple[Direction, tuple[Position, ...]]: ...

    def minimax_move(
        self,
        observation: AgentObservation,
        depth: int = 4,
    ) -> tuple[Direction, tuple[Position, ...]]: ...


@runtime_checkable
class MazeEngineProtocol(Protocol):
    """Lane 1: Authoritative maze, physics, Fog of War, ghosts, and search."""

    def reset(
        self,
        layout: StaticMazeLayout,
        config: GameConfig,
        agent_ids: Sequence[str],
        seed: int = 0,
    ) -> None: ...

    def build_observation(
        self,
        agent_id: str,
        public_auction: PublicAuctionState | None,
        market_avg_price: float,
        last_auction_summary: PublicAuctionSummary | None = None,
    ) -> AgentObservation: ...

    def apply_auction_item(
        self,
        winner_id: str,
        item_type: ItemType,
    ) -> tuple[GameEvent, ...]: ...

    def step(
        self,
        actions: Mapping[str, Direction],
    ) -> tuple[GameEvent, ...]: ...

    def get_total_money_supply(self) -> float: ...
    def get_remaining_coins_count(self) -> int: ...
    def get_living_agent_wallets(self) -> MappingProxyType[str, float]: ...
    def get_agent_states(self) -> tuple[SelfAgentState, ...]: ...
    def get_ghost_snapshots(self) -> tuple[GhostTelemetrySnapshot, ...]: ...
    def is_game_over(self) -> bool: ...


@runtime_checkable
class MarketProtocol(Protocol):
    """Lane 2: Auctioneer, Vickrey/Dutch mechanisms, inflation, and order book."""

    def reset(self, config: GameConfig, seed: int = 0) -> None: ...

    def compute_reserve_price(
        self,
        item_type: ItemType,
        total_money_supply: float,
    ) -> float: ...

    def maybe_open_auction(
        self,
        turn: int,
        total_money_supply: float,
        low_life_count: int = 0,
    ) -> PublicAuctionState | None: ...

    def submit_bid(
        self,
        bid: Bid,
        agent_wallet: float,
    ) -> bool: ...

    def step_auction(
        self,
        turn: int,
        agent_wallets: Mapping[str, float],
    ) -> tuple[AuctionOrderBook | None, AuctionResult | None]: ...

    def get_public_state(self) -> PublicAuctionState | None: ...
    def get_average_market_price(self) -> float: ...
    def get_history(self) -> tuple[AuctionResult, ...]: ...


@runtime_checkable
class DecisionTreeProtocol(Protocol):
    """Lane 3: Trainable & explainable ID3 classifier interface."""

    @property
    def tree_id(self) -> str: ...

    @property
    def generation(self) -> int: ...

    @property
    def profile(self) -> BehaviorProfile: ...

    def predict(self, features: FeatureVector) -> ID3DecisionTrace: ...
    def to_dict(self) -> dict[str, Any]: ...

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DecisionTreeProtocol: ...


@runtime_checkable
class EvolutionPipelineProtocol(Protocol):
    """Lane 3: Top-25% ROI relabeling & generational ID3 training."""

    def evolve_generation(
        self,
        generation: int,
        summaries: Sequence[MatchSummary],
        decision_logs: Sequence[DecisionLogRecord],
    ) -> tuple[MappingProxyType[BehaviorProfile, DecisionTreeProtocol], tuple[DecisionLogRecord, ...]]: ...


@runtime_checkable
class TelemetrySinkProtocol(Protocol):
    """Lane 4: Headless runner metrics, charts, and real-time dashboard sink."""

    def on_match_start(
        self,
        match_id: str,
        layout: StaticMazeLayout,
        config: GameConfig,
    ) -> None: ...

    def on_tick(self, tick: TelemetryTick) -> None: ...
    def on_match_end(self, summary: MatchSummary) -> None: ...


@runtime_checkable
class AgentProtocol(Protocol):
    """Agent policy contract; exposes no mutable game state."""

    @property
    def agent_id(self) -> str: ...

    @property
    def profile(self) -> BehaviorProfile: ...

    def decide(self, observation: AgentObservation) -> AgentAction: ...


# =============================================================================
# Canonical Scoring, Feature Discretization & JSON Serialization
# =============================================================================


def compute_score(
    wallet: float,
    turns_survived: int,
    remaining_lives: int,
) -> float:
    """Compute official score: Wallet + (0.3 * Turns_Survived) + (10 * Remaining_Lives)."""
    w = _validate_non_negative_number("wallet", wallet)
    if isinstance(turns_survived, bool) or not isinstance(turns_survived, int):
        raise TypeError("turns_survived must be an integer")
    if isinstance(remaining_lives, bool) or not isinstance(remaining_lives, int):
        raise TypeError("remaining_lives must be an integer")
    if turns_survived < 0:
        raise ValueError(f"turns_survived must be non-negative, got {turns_survived}")
    if remaining_lives < 0:
        raise ValueError(f"remaining_lives must be non-negative, got {remaining_lives}")
    return round(w + (0.3 * turns_survived) + (10.0 * remaining_lives), 6)


def discretize_features(
    observation: AgentObservation,
    config: GameConfig | None = None,
) -> FeatureVector:
    """Extract the canonical 5-feature discrete vector solely from AgentObservation."""
    cfg = config if config is not None else GameConfig()
    self_pos = observation.self_state.position

    # Strictly use ghosts visible inside Fog of War (or Sonar) — never global state.
    if observation.visible_ghosts:
        min_ghost_dist = min(
            self_pos.manhattan_distance(g.position)
            for g in observation.visible_ghosts
        )
        if min_ghost_dist <= cfg.minimax_trigger_distance:
            ghost_bucket = GhostDistanceBucket.CRITICAL
        elif min_ghost_dist <= 6:
            ghost_bucket = GhostDistanceBucket.NEAR
        else:
            ghost_bucket = GhostDistanceBucket.SAFE
    else:
        ghost_bucket = GhostDistanceBucket.SAFE

    life_bucket = (
        LifeStatusBucket.LOW
        if observation.self_state.lives <= cfg.low_life_threshold
        else LifeStatusBucket.HEALTHY
    )

    avg_price = max(1.0, float(observation.market_avg_price))
    wallet = observation.self_state.wallet
    if wallet < 0.75 * avg_price:
        wealth_bucket = WealthTierBucket.POOR
    elif wallet >= 1.5 * avg_price:
        wealth_bucket = WealthTierBucket.RICH
    else:
        wealth_bucket = WealthTierBucket.MEDIUM

    auction_category = (
        observation.public_auction.item_category
        if observation.public_auction is not None
        else ItemCategory.NONE
    )

    if observation.sonar_active:
        fog_bucket = FogUncertaintyBucket.LOW
    else:
        total_walkable = max(1, observation.static_layout.total_walkable_tiles)
        explored_ratio = len(observation.explored_tiles) / total_walkable
        fog_bucket = (
            FogUncertaintyBucket.HIGH
            if explored_ratio < 0.5
            else FogUncertaintyBucket.LOW
        )

    return FeatureVector(
        ghost_distance=ghost_bucket,
        life_status=life_bucket,
        wealth_tier=wealth_bucket,
        auction_item_type=auction_category,
        fog_uncertainty=fog_bucket,
    )


def _format_key(key: object) -> str:
    if isinstance(key, Enum):
        return str(key.value)
    if isinstance(key, Position):
        return f"{key.row},{key.col}"
    return str(key)


def _key_sort_tuple(key: object) -> tuple[int, tuple[int, int] | str]:
    if isinstance(key, Position):
        return (0, (key.row, key.col))
    return (1, _format_key(key))


def to_json_dict(obj: object) -> Any:
    """Convert frozen dataclasses, Enums, frozensets, and MappingProxyType to JSON types.

    Avoids `dataclasses.asdict()` because `asdict()` performs expensive deep copies
    and fails on `MappingProxyType`.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_json_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        sorted_items = sorted(obj.items(), key=lambda kv: _key_sort_tuple(kv[0]))
        return {_format_key(k): to_json_dict(v) for k, v in sorted_items}
    if isinstance(obj, (frozenset, set)):
        converted = [to_json_dict(item) for item in obj]
        return sorted(converted, key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(obj, (tuple, list)):
        return [to_json_dict(item) for item in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON-serializable")


class ContractJSONEncoder(json.JSONEncoder):
    """JSONEncoder delegating unsupported contract types to `to_json_dict`."""

    def default(self, o: Any) -> Any:
        return to_json_dict(o)


def dumps_contract(obj: object, *, indent: int | None = None) -> str:
    """Serialize any contract instance into a deterministic JSON string."""
    return json.dumps(to_json_dict(obj), indent=indent, ensure_ascii=False)
