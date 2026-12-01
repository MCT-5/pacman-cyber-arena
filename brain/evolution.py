"""Synthetic dataset generation, ROI-based relabeling, and generational ID3 evolution."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import replace
from types import MappingProxyType

from core.contracts import (
    BehaviorProfile,
    DecisionClass,
    DecisionLogRecord,
    DecisionTreeProtocol,
    FeatureVector,
    FogUncertaintyBucket,
    GhostDistanceBucket,
    ItemCategory,
    LifeStatusBucket,
    MatchSummary,
    WealthTierBucket,
)

from brain.id3 import ID3DecisionTree

_ALL_GHOST = tuple(GhostDistanceBucket)
_ALL_LIFE = tuple(LifeStatusBucket)
_ALL_WEALTH = tuple(WealthTierBucket)
_ALL_ITEM_CAT = tuple(ItemCategory)
_ALL_FOG = tuple(FogUncertaintyBucket)

_ALL_FEATURE_VECTORS: tuple[FeatureVector, ...] = tuple(
    FeatureVector(
        ghost_distance=g,
        life_status=l,
        wealth_tier=w,
        auction_item_type=a,
        fog_uncertainty=f,
    )
    for g in _ALL_GHOST
    for l in _ALL_LIFE
    for w in _ALL_WEALTH
    for a in _ALL_ITEM_CAT
    for f in _ALL_FOG
)

_PROFILE_ORDER: tuple[BehaviorProfile, ...] = (
    BehaviorProfile.PREDATOR,
    BehaviorProfile.SPECULATOR,
    BehaviorProfile.SURVIVOR,
    BehaviorProfile.BALANCED,
)


def _policy_label(features: FeatureVector, profile: BehaviorProfile) -> DecisionClass:
    """Assign a realistic profile-specific DecisionClass for a FeatureVector."""
    ghost = features.ghost_distance
    life = features.life_status
    wealth = features.wealth_tier
    auction = features.auction_item_type
    fog = features.fog_uncertainty

    if profile is BehaviorProfile.PREDATOR:
        if auction is ItemCategory.OFFENSIVE and wealth is not WealthTierBucket.POOR:
            return DecisionClass.AGGRESSIVE_BID
        if auction is ItemCategory.INFO and fog is FogUncertaintyBucket.HIGH and wealth is WealthTierBucket.RICH:
            return DecisionClass.AGGRESSIVE_BID
        if ghost is GhostDistanceBucket.CRITICAL:
            if life is LifeStatusBucket.LOW:
                if auction is ItemCategory.SURVIVAL and wealth is not WealthTierBucket.POOR:
                    return DecisionClass.AGGRESSIVE_BID
                return DecisionClass.FLEE_MINIMAX
            return DecisionClass.HUNT_POWER
        if ghost is GhostDistanceBucket.NEAR:
            if life is LifeStatusBucket.HEALTHY:
                return DecisionClass.HUNT_POWER
            if auction is not ItemCategory.NONE:
                return DecisionClass.CONSERVATIVE_BID
            return DecisionClass.FLEE_MINIMAX
        if auction is not ItemCategory.NONE:
            if wealth is WealthTierBucket.RICH and auction is not ItemCategory.SURVIVAL:
                return DecisionClass.AGGRESSIVE_BID
            return DecisionClass.CONSERVATIVE_BID
        return DecisionClass.EXPLORE_ASTAR

    if profile is BehaviorProfile.SPECULATOR:
        if ghost is GhostDistanceBucket.CRITICAL:
            if auction is ItemCategory.SURVIVAL and wealth is WealthTierBucket.RICH:
                return DecisionClass.AGGRESSIVE_BID
            return DecisionClass.FLEE_MINIMAX
        if auction is not ItemCategory.NONE:
            if wealth is WealthTierBucket.RICH:
                return DecisionClass.AGGRESSIVE_BID
            if wealth is WealthTierBucket.MEDIUM and (
                auction in (ItemCategory.OFFENSIVE, ItemCategory.INFO)
                or fog is FogUncertaintyBucket.HIGH
            ):
                return DecisionClass.AGGRESSIVE_BID
            return DecisionClass.CONSERVATIVE_BID
        if ghost is GhostDistanceBucket.NEAR:
            if (
                life is LifeStatusBucket.HEALTHY
                and wealth is WealthTierBucket.RICH
                and fog is FogUncertaintyBucket.LOW
            ):
                return DecisionClass.HUNT_POWER
            if life is LifeStatusBucket.LOW:
                return DecisionClass.FLEE_MINIMAX
        return DecisionClass.EXPLORE_ASTAR

    if profile is BehaviorProfile.SURVIVOR:
        if ghost is GhostDistanceBucket.CRITICAL:
            if auction is ItemCategory.SURVIVAL and wealth is not WealthTierBucket.POOR:
                return DecisionClass.AGGRESSIVE_BID
            if (
                life is LifeStatusBucket.HEALTHY
                and wealth is WealthTierBucket.RICH
                and fog is FogUncertaintyBucket.LOW
                and auction is ItemCategory.OFFENSIVE
            ):
                return DecisionClass.HUNT_POWER
            return DecisionClass.FLEE_MINIMAX
        if ghost is GhostDistanceBucket.NEAR:
            if life is LifeStatusBucket.LOW:
                if auction is ItemCategory.SURVIVAL and wealth is not WealthTierBucket.POOR:
                    return DecisionClass.AGGRESSIVE_BID
                return DecisionClass.FLEE_MINIMAX
            if auction is ItemCategory.SURVIVAL and wealth is not WealthTierBucket.POOR:
                return DecisionClass.AGGRESSIVE_BID
            if auction is not ItemCategory.NONE:
                return DecisionClass.CONSERVATIVE_BID
            if fog is FogUncertaintyBucket.HIGH:
                return DecisionClass.FLEE_MINIMAX
            return DecisionClass.EXPLORE_ASTAR
        if auction is ItemCategory.SURVIVAL and wealth is WealthTierBucket.RICH:
            return DecisionClass.AGGRESSIVE_BID
        if auction is not ItemCategory.NONE:
            return DecisionClass.CONSERVATIVE_BID
        return DecisionClass.EXPLORE_ASTAR

    # BehaviorProfile.BALANCED
    if ghost is GhostDistanceBucket.CRITICAL:
        if life is LifeStatusBucket.LOW:
            return DecisionClass.FLEE_MINIMAX
        if wealth is WealthTierBucket.RICH and fog is FogUncertaintyBucket.LOW:
            return DecisionClass.HUNT_POWER
        if auction is ItemCategory.SURVIVAL and wealth is WealthTierBucket.MEDIUM:
            return DecisionClass.CONSERVATIVE_BID
        return DecisionClass.FLEE_MINIMAX
    if ghost is GhostDistanceBucket.NEAR:
        if life is LifeStatusBucket.LOW:
            if auction is ItemCategory.SURVIVAL and wealth is not WealthTierBucket.POOR:
                return DecisionClass.AGGRESSIVE_BID
            return DecisionClass.FLEE_MINIMAX
        if auction is ItemCategory.OFFENSIVE and wealth is WealthTierBucket.RICH:
            return DecisionClass.AGGRESSIVE_BID
        if auction is not ItemCategory.NONE:
            return DecisionClass.CONSERVATIVE_BID
        if fog is FogUncertaintyBucket.LOW and wealth is not WealthTierBucket.POOR:
            return DecisionClass.HUNT_POWER
        return DecisionClass.EXPLORE_ASTAR
    if auction is not ItemCategory.NONE:
        if wealth is WealthTierBucket.RICH and (
            auction is ItemCategory.OFFENSIVE
            or (auction is ItemCategory.INFO and fog is FogUncertaintyBucket.HIGH)
            or (auction is ItemCategory.SURVIVAL and life is LifeStatusBucket.LOW)
        ):
            return DecisionClass.AGGRESSIVE_BID
        return DecisionClass.CONSERVATIVE_BID
    return DecisionClass.EXPLORE_ASTAR


def generate_synthetic_dataset(
    seed: int = 42,
    samples_per_profile: int = 200,
    profile: BehaviorProfile = BehaviorProfile.BALANCED,
) -> list[tuple[FeatureVector, DecisionClass]]:
    """Generate deterministic labeled training samples for a given BehaviorProfile."""
    if isinstance(samples_per_profile, bool) or not isinstance(samples_per_profile, int):
        raise TypeError("samples_per_profile must be an integer")
    if samples_per_profile <= 0:
        raise ValueError(
            f"samples_per_profile must be positive, got {samples_per_profile}"
        )

    prof = BehaviorProfile(profile)
    rng = random.Random(seed)
    pool = list(_ALL_FEATURE_VECTORS)
    rng.shuffle(pool)

    selected: list[FeatureVector] = []
    if samples_per_profile <= len(pool):
        selected = pool[:samples_per_profile]
    else:
        selected.extend(pool)
        remaining = samples_per_profile - len(pool)
        selected.extend(rng.choice(pool) for _ in range(remaining))

    return [(fv, _policy_label(fv, prof)) for fv in selected]


def relabel_decision_by_roi(record: DecisionLogRecord) -> DecisionLogRecord:
    """Relabel a DecisionLogRecord using realized ROI and score/survival outcomes."""
    orig = record.original_decision
    score_delta = record.post_score - record.pre_score
    roi = record.realized_roi
    ghost = record.features.ghost_distance
    life = record.features.life_status
    wealth = record.features.wealth_tier

    new_decision = orig

    if orig is DecisionClass.AGGRESSIVE_BID and roi < 0.0:
        new_decision = (
            DecisionClass.FLEE_MINIMAX
            if ghost is GhostDistanceBucket.CRITICAL
            else DecisionClass.CONSERVATIVE_BID
        )
    elif ghost is GhostDistanceBucket.CRITICAL and score_delta < 0.0:
        new_decision = DecisionClass.FLEE_MINIMAX
    elif orig is DecisionClass.CONSERVATIVE_BID and roi > 0.0 and wealth is WealthTierBucket.RICH:
        new_decision = DecisionClass.AGGRESSIVE_BID
    elif roi > 0.0 and (
        orig is DecisionClass.HUNT_POWER
        or (
            ghost is GhostDistanceBucket.CRITICAL
            and score_delta > 0.0
            and orig not in (DecisionClass.AGGRESSIVE_BID, DecisionClass.CONSERVATIVE_BID)
        )
    ):
        new_decision = DecisionClass.HUNT_POWER
    elif orig is DecisionClass.HUNT_POWER and (roi < 0.0 or score_delta < 0.0):
        new_decision = (
            DecisionClass.FLEE_MINIMAX
            if ghost in (GhostDistanceBucket.CRITICAL, GhostDistanceBucket.NEAR)
            else DecisionClass.EXPLORE_ASTAR
        )
    elif orig is DecisionClass.CONSERVATIVE_BID and roi < 0.0:
        new_decision = (
            DecisionClass.EXPLORE_ASTAR
            if ghost is GhostDistanceBucket.SAFE
            else DecisionClass.FLEE_MINIMAX
        )
    elif (
        orig is DecisionClass.EXPLORE_ASTAR
        and ghost is GhostDistanceBucket.NEAR
        and life is LifeStatusBucket.LOW
        and score_delta < 0.0
    ):
        new_decision = DecisionClass.FLEE_MINIMAX
    elif (
        orig is DecisionClass.FLEE_MINIMAX
        and ghost is GhostDistanceBucket.SAFE
        and score_delta < 0.0
    ):
        new_decision = DecisionClass.EXPLORE_ASTAR

    return replace(
        record,
        adjusted_decision=new_decision,
        was_relabeled=(new_decision is not orig),
    )


class EvolutionPipeline:
    """Top-25% survivor selection, ROI relabeling, and generational ID3 evolution."""

    def __init__(
        self,
        seed: int = 42,
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_gain: float = 0.01,
        synthetic_floor_samples: int = 144,
        top_fraction: float = 0.25,
    ) -> None:
        if max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {max_depth}")
        if min_samples_split < 1:
            raise ValueError(f"min_samples_split must be >= 1, got {min_samples_split}")
        if not math.isfinite(min_gain) or min_gain < 0.0:
            raise ValueError(f"min_gain must be finite and >= 0.0, got {min_gain}")
        if synthetic_floor_samples < 1:
            raise ValueError(
                f"synthetic_floor_samples must be >= 1, got {synthetic_floor_samples}"
            )
        if not (0.0 < top_fraction <= 1.0):
            raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")

        self._seed = seed
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_gain = min_gain
        self._synthetic_floor_samples = synthetic_floor_samples
        self._top_fraction = top_fraction

    def _extract_top_agent_keys(
        self,
        summaries: Sequence[MatchSummary],
        decision_logs: Sequence[DecisionLogRecord],
    ) -> set[tuple[str, str]]:
        """Identify (match_id, agent_id) pairs belonging to the top 25% scorers."""
        top_keys: set[tuple[str, str]] = set()
        if summaries:
            for summary in summaries:
                if summary.top_quartile_agent_ids:
                    for agent_id in summary.top_quartile_agent_ids:
                        top_keys.add((summary.match_id, agent_id))
                elif summary.standings:
                    ranked = sorted(
                        summary.standings,
                        key=lambda s: (-s.final_score, s.rank, s.agent_id),
                    )
                    count = max(1, math.ceil(len(ranked) * self._top_fraction))
                    for standing in ranked[:count]:
                        top_keys.add((summary.match_id, standing.agent_id))
            return top_keys

        if not decision_logs:
            return top_keys

        best_by_key: dict[tuple[str, str], tuple[int, float]] = {}
        for rec in decision_logs:
            key = (rec.match_id, rec.agent_id)
            prev = best_by_key.get(key)
            if prev is None or (rec.turn, rec.post_score) >= prev:
                best_by_key[key] = (rec.turn, rec.post_score)
        scores_by_key = {k: v[1] for k, v in best_by_key.items()}
        ranked_keys = sorted(
            scores_by_key.items(),
            key=lambda kv: (-kv[1], kv[0][0], kv[0][1]),
        )
        count = max(1, math.ceil(len(ranked_keys) * self._top_fraction))
        return {key for key, _ in ranked_keys[:count]}

    def evolve_generation(
        self,
        generation: int,
        summaries: Sequence[MatchSummary],
        decision_logs: Sequence[DecisionLogRecord],
    ) -> tuple[MappingProxyType[BehaviorProfile, DecisionTreeProtocol], tuple[DecisionLogRecord, ...]]:
        """Filter top-25% logs, relabel by ROI, and train pruned ID3 trees per profile."""
        top_keys = self._extract_top_agent_keys(summaries, decision_logs)
        elite_logs = [
            rec for rec in decision_logs if (rec.match_id, rec.agent_id) in top_keys
        ]
        relabeled_logs = tuple(relabel_decision_by_roi(rec) for rec in elite_logs)

        trees: dict[BehaviorProfile, DecisionTreeProtocol] = {}
        for idx, profile in enumerate(_PROFILE_ORDER):
            profile_samples = [
                (rec.features, rec.adjusted_decision)
                for rec in relabeled_logs
                if rec.profile is profile
            ]
            if profile is BehaviorProfile.BALANCED and not profile_samples and relabeled_logs:
                profile_samples = [
                    (rec.features, rec.adjusted_decision) for rec in relabeled_logs
                ]

            floor = generate_synthetic_dataset(
                seed=self._seed + generation * 97 + idx * 13,
                samples_per_profile=self._synthetic_floor_samples,
                profile=profile,
            )

            if profile_samples:
                # Ensure real elite experience outweighs the regularization floor.
                min_real_weight = len(floor) * 2
                weighted_real = list(profile_samples)
                while len(weighted_real) < min_real_weight:
                    weighted_real.extend(profile_samples)
                combined = weighted_real + floor
            else:
                combined = list(floor)

            rng = random.Random(self._seed + generation * 193 + idx * 31)
            rng.shuffle(combined)

            if len(combined) >= 25:
                split_idx = max(1, int(len(combined) * 0.8))
                train_samples = combined[:split_idx]
                val_samples = combined[split_idx:]
            else:
                train_samples = combined
                val_samples = []

            tree = ID3DecisionTree(
                tree_id=f"{profile.value.lower()}_gen{generation}",
                generation=generation,
                profile=profile,
            )
            tree.fit(
                train_samples,
                max_depth=self._max_depth,
                min_samples_split=self._min_samples_split,
                min_gain=0.0,
            )
            tree.prune_by_gain(self._min_gain)
            if val_samples:
                tree.post_prune_validation(val_samples)

            trees[profile] = tree

        return MappingProxyType(trees), relabeled_logs
