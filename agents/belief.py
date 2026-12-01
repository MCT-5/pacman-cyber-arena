"""Observer-scoped Bayesian spatial belief tracking for ghosts and rivals."""

from __future__ import annotations

import math
from types import MappingProxyType

from core.contracts import (
    AgentObservation,
    BeliefHeatmap,
    Position,
    StaticMazeLayout,
)


class BayesianBeliefTracker:
    """Maintains normalized Markov-diffused spatial beliefs strictly from AgentObservation.

    Uses flat index-aligned arrays and precomputed graph adjacency so per-tick
    diffusion and sighting updates avoid repeated ``Position.__hash__`` lookups.
    """

    __slots__ = (
        "_layout_key",
        "_width",
        "_height",
        "_walkable",
        "_pos_to_idx",
        "_neighbor_indices",
        "_diff_share_factors",
        "_ghost_vec",
        "_rival_vec",
        "_ghost_buf",
        "_rival_buf",
        "_known_coins",
        "_last_heatmap",
        "_ghost_dict_cache",
        "_rival_dict_cache",
        "_ghost_proxy_cache",
        "_rival_proxy_cache",
        "_initialized",
    )

    def __init__(self) -> None:
        self._layout_key: tuple[str, int, int, tuple[tuple[bool, ...], ...]] | None = None
        self._width: int = 0
        self._height: int = 0
        self._walkable: tuple[Position, ...] = ()
        self._pos_to_idx: dict[Position, int] = {}
        self._neighbor_indices: tuple[tuple[int, ...], ...] = ()
        self._diff_share_factors: tuple[float, ...] = ()
        self._ghost_vec: list[float] = []
        self._rival_vec: list[float] = []
        self._ghost_buf: list[float] = []
        self._rival_buf: list[float] = []
        self._known_coins: set[Position] = set()
        self._last_heatmap: BeliefHeatmap | None = None
        self._ghost_dict_cache: dict[Position, float] | None = None
        self._rival_dict_cache: dict[Position, float] | None = None
        self._ghost_proxy_cache: MappingProxyType[Position, float] | None = None
        self._rival_proxy_cache: MappingProxyType[Position, float] | None = None
        self._initialized: bool = False

    def _init_layout(
        self,
        layout: StaticMazeLayout,
        observation: AgentObservation,
    ) -> None:
        walkable_list: list[Position] = []
        pos_to_idx: dict[Position, int] = {}
        for r in range(layout.height):
            for c in range(layout.width):
                pos = Position(r, c)
                if not layout.is_wall(pos):
                    pos_to_idx[pos] = len(walkable_list)
                    walkable_list.append(pos)

        n = len(walkable_list)
        neighbor_indices: list[tuple[int, ...]] = []
        share_factors: list[float] = []
        for pos in walkable_list:
            nbr_idxs = tuple(
                pos_to_idx[nxt]
                for _, nxt in layout.walkable_neighbors(pos)
                if nxt in pos_to_idx
            )
            neighbor_indices.append(nbr_idxs)
            share_factors.append(0.8 / len(nbr_idxs) if nbr_idxs else 0.0)

        self._width = layout.width
        self._height = layout.height
        self._walkable = tuple(walkable_list)
        self._pos_to_idx = pos_to_idx
        self._neighbor_indices = tuple(neighbor_indices)
        self._diff_share_factors = tuple(share_factors)
        self._known_coins = (
            set(layout.initial_coins)
            | set(observation.visible_coins)
            | set(observation.remembered_coins)
        )

        if n > 0:
            uniform = 1.0 / n
            self._ghost_vec = [uniform] * n
            self._rival_vec = [uniform] * n
            self._ghost_buf = [0.0] * n
            self._rival_buf = [0.0] * n
        else:
            self._ghost_vec = []
            self._rival_vec = []
            self._ghost_buf = []
            self._rival_buf = []

        self._layout_key = (layout.layout_name, layout.width, layout.height, layout.walls)
        self._ghost_dict_cache = None
        self._rival_dict_cache = None
        self._ghost_proxy_cache = None
        self._rival_proxy_cache = None
        self._initialized = True

    def _diffuse_into(self, src: list[float], dst: list[float]) -> None:
        n = len(self._walkable)
        if n == 0:
            return
        for i in range(n):
            dst[i] = 0.0

        nbrs_all = self._neighbor_indices
        shares = self._diff_share_factors
        for i in range(n):
            mass = src[i]
            if mass <= 0.0 or not math.isfinite(mass):
                continue
            nbrs = nbrs_all[i]
            if not nbrs:
                dst[i] += mass
            else:
                dst[i] += 0.2 * mass
                step_share = mass * shares[i]
                for j in nbrs:
                    dst[j] += step_share

        floor = 0.02 / n
        for i in range(n):
            dst[i] = 0.98 * dst[i] + floor

    def _normalize_into(
        self,
        vec: list[float],
        visible_mask: bytearray,
    ) -> None:
        n = len(self._walkable)
        if n == 0:
            return

        total = 0.0
        for i in range(n):
            v = vec[i]
            if v > 0.0 and math.isfinite(v):
                total += v
            else:
                vec[i] = 0.0

        if total <= 0.0:
            hidden_count = n - sum(visible_mask)
            if hidden_count > 0:
                uniform = 1.0 / hidden_count
                for i in range(n):
                    vec[i] = 0.0 if visible_mask[i] else uniform
            else:
                uniform = 1.0 / n
                for i in range(n):
                    vec[i] = uniform
            return

        inv = 1.0 / total
        for i in range(n):
            v = vec[i] * inv
            vec[i] = 1.0 if v > 1.0 else (0.0 if v < 0.0 else v)

    @staticmethod
    def _shannon_entropy_vec(vec: list[float]) -> float:
        entropy = 0.0
        log2 = math.log2
        for prob in vec:
            if prob > 0.0:
                entropy -= prob * log2(prob)
        if not math.isfinite(entropy) or entropy < 0.0:
            return 0.0
        return entropy

    def _build_heatmap_map(self, vec: list[float]) -> dict[Position, float]:
        walkable = self._walkable
        return {
            walkable[i]: (1.0 if p > 1.0 else round(p, 6))
            for i, p in enumerate(vec)
            if p >= 2e-3
        }

    def update(self, observation: AgentObservation) -> BeliefHeatmap:
        """Advance Markov diffusion and condition beliefs on current FoV observations."""
        layout = observation.static_layout
        layout_key = (layout.layout_name, layout.width, layout.height, layout.walls)
        if not self._initialized or self._layout_key != layout_key:
            self._init_layout(layout, observation)

        n = len(self._walkable)
        if n == 0:
            heatmap = BeliefHeatmap(
                agent_id=observation.self_state.agent_id,
                turn=observation.turn,
            )
            self._last_heatmap = heatmap
            return heatmap

        self._ghost_dict_cache = None
        self._rival_dict_cache = None
        self._ghost_proxy_cache = None
        self._rival_proxy_cache = None

        self_pos = observation.self_state.position
        pos_to_idx = self._pos_to_idx
        walkable = self._walkable
        visible_mask = bytearray(n)
        visible_indices: list[int] = []

        if observation.sonar_active:
            for i in range(n):
                visible_mask[i] = 1
            visible_indices = list(range(n))
        else:
            radius = max(0, int(observation.visibility_radius))
            r0 = self_pos.row
            c0 = self_pos.col
            r_min = max(0, r0 - radius)
            r_max = min(self._height - 1, r0 + radius)
            for rr in range(r_min, r_max + 1):
                rem = radius - abs(rr - r0)
                c_min = max(0, c0 - rem)
                c_max = min(self._width - 1, c0 + rem)
                for cc in range(c_min, c_max + 1):
                    idx = pos_to_idx.get(Position(rr, cc))
                    if idx is not None:
                        visible_mask[idx] = 1
                        visible_indices.append(idx)

        ghost_b = self._ghost_buf
        rival_b = self._rival_buf
        self._diffuse_into(self._ghost_vec, ghost_b)
        self._diffuse_into(self._rival_vec, rival_b)

        # Observed coin disappearances strictly inside FoV signal recent rival visits.
        visible_coins = observation.visible_coins
        if self._known_coins:
            nbrs_all = self._neighbor_indices
            for idx in visible_indices:
                tile = walkable[idx]
                if (
                    tile != self_pos
                    and tile in self._known_coins
                    and tile not in visible_coins
                ):
                    self._known_coins.discard(tile)
                    rival_b[idx] *= 2.5
                    for nbr_idx in nbrs_all[idx]:
                        rival_b[nbr_idx] *= 1.5

        if self_pos in self._known_coins and self_pos not in visible_coins:
            self._known_coins.discard(self_pos)
        self._known_coins.update(visible_coins)

        # Direct sighting conditioning for ghosts.
        ghost_counts: dict[int, int] = {}
        for ghost in observation.visible_ghosts:
            g_idx = pos_to_idx.get(ghost.position)
            if g_idx is not None:
                ghost_counts[g_idx] = ghost_counts.get(g_idx, 0) + 1
        for idx in visible_indices:
            if idx not in ghost_counts:
                ghost_b[idx] = 0.0
        for g_idx, count in ghost_counts.items():
            cur = ghost_b[g_idx] * 10.0
            ghost_b[g_idx] = (cur if cur > 0.4 else 0.4) * count

        # Direct sighting conditioning for rivals.
        rival_counts: dict[int, int] = {}
        for agent in observation.visible_agents:
            if agent.alive:
                r_idx = pos_to_idx.get(agent.position)
                if r_idx is not None:
                    rival_counts[r_idx] = rival_counts.get(r_idx, 0) + 1
        for idx in visible_indices:
            if idx not in rival_counts:
                rival_b[idx] = 0.0
        for r_idx, count in rival_counts.items():
            cur = rival_b[r_idx] * 10.0
            rival_b[r_idx] = (cur if cur > 0.4 else 0.4) * count

        self._normalize_into(ghost_b, visible_mask)
        self._normalize_into(rival_b, visible_mask)
        self._ghost_vec, self._ghost_buf = ghost_b, self._ghost_vec
        self._rival_vec, self._rival_buf = rival_b, self._rival_vec

        h_ghost = self._shannon_entropy_vec(self._ghost_vec)
        h_rival = self._shannon_entropy_vec(self._rival_vec)
        entropy = round(max(0.0, 0.5 * (h_ghost + h_rival)), 6)

        heatmap = BeliefHeatmap(
            agent_id=observation.self_state.agent_id,
            ghost_probabilities=self._build_heatmap_map(self._ghost_vec),
            rival_probabilities=self._build_heatmap_map(self._rival_vec),
            entropy=entropy,
            turn=observation.turn,
        )
        self._last_heatmap = heatmap
        return heatmap

    def get_heatmap(self) -> BeliefHeatmap | None:
        return self._last_heatmap

    def get_ghost_probabilities(self) -> MappingProxyType[Position, float]:
        if self._ghost_proxy_cache is None:
            walkable = self._walkable
            d = {walkable[i]: p for i, p in enumerate(self._ghost_vec)}
            self._ghost_dict_cache = d
            self._ghost_proxy_cache = MappingProxyType(d)
        return self._ghost_proxy_cache

    def get_rival_probabilities(self) -> MappingProxyType[Position, float]:
        if self._rival_proxy_cache is None:
            walkable = self._walkable
            d = {walkable[i]: p for i, p in enumerate(self._rival_vec)}
            self._rival_dict_cache = d
            self._rival_proxy_cache = MappingProxyType(d)
        return self._rival_proxy_cache

    def local_ghost_danger(self, pos: Position, radius: int = 3) -> float:
        """Return total ghost probability mass within Manhattan ``radius`` of ``pos``."""
        if not self._ghost_vec or radius < 0:
            return 0.0
        r0 = pos.row
        c0 = pos.col
        r_min = max(0, r0 - radius)
        r_max = min(self._height - 1, r0 + radius)
        pos_to_idx = self._pos_to_idx
        vec = self._ghost_vec
        danger = 0.0
        for rr in range(r_min, r_max + 1):
            rem = radius - abs(rr - r0)
            c_min = max(0, c0 - rem)
            c_max = min(self._width - 1, c0 + rem)
            for cc in range(c_min, c_max + 1):
                idx = pos_to_idx.get(Position(rr, cc))
                if idx is not None:
                    danger += vec[idx]
        return 1.0 if danger > 1.0 else (0.0 if danger < 0.0 else danger)
