"""Comprehensive unit and isolation tests for Lane 3 (brain/)."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from types import MappingProxyType

import pytest

from core.contracts import (
    AgentMatchStanding,
    BehaviorProfile,
    DecisionClass,
    DecisionLogRecord,
    DecisionTreeProtocol,
    EvolutionPipelineProtocol,
    FeatureName,
    FeatureVector,
    FogUncertaintyBucket,
    GhostDistanceBucket,
    ItemCategory,
    ItemType,
    LifeStatusBucket,
    MatchSummary,
    TreeVisualEdge,
    TreeVisualNode,
    TreeVisualPayload,
    WealthTierBucket,
    dumps_contract,
)

import brain
from brain import (
    EvolutionPipeline,
    ID3DecisionTree,
    ID3Node,
    build_tree_visual_payload,
    discretize_continuous,
    discretize_series,
    generate_synthetic_dataset,
    information_gain,
    relabel_decision_by_roi,
    shannon_entropy,
)


def _fv(
    ghost: GhostDistanceBucket = GhostDistanceBucket.SAFE,
    life: LifeStatusBucket = LifeStatusBucket.HEALTHY,
    wealth: WealthTierBucket = WealthTierBucket.MEDIUM,
    auction: ItemCategory = ItemCategory.NONE,
    fog: FogUncertaintyBucket = FogUncertaintyBucket.LOW,
) -> FeatureVector:
    return FeatureVector(
        ghost_distance=ghost,
        life_status=life,
        wealth_tier=wealth,
        auction_item_type=auction,
        fog_uncertainty=fog,
    )


# =============================================================================
# Re-exports & Protocol Conformance
# =============================================================================


def test_package_reexports_and_protocols() -> None:
    expected = {
        "ID3Node",
        "ID3DecisionTree",
        "build_tree_visual_payload",
        "EvolutionPipeline",
        "generate_synthetic_dataset",
        "shannon_entropy",
        "information_gain",
        "discretize_continuous",
        "relabel_decision_by_roi",
    }
    assert expected.issubset(set(brain.__all__))
    for name in expected:
        assert hasattr(brain, name)

    tree = ID3DecisionTree(generation=1, profile=BehaviorProfile.PREDATOR)
    pipeline = EvolutionPipeline()
    assert isinstance(tree, DecisionTreeProtocol)
    assert isinstance(pipeline, EvolutionPipelineProtocol)


# =============================================================================
# Entropy, Information Gain & Discretization
# =============================================================================


def test_shannon_entropy_exact_values() -> None:
    assert shannon_entropy([]) == 0.0
    assert shannon_entropy(["A", "A", "A"]) == 0.0
    assert shannon_entropy(["A", "B"]) == pytest.approx(1.0, abs=1e-12)
    assert shannon_entropy(["A", "B", "C", "D"]) == pytest.approx(2.0, abs=1e-12)

    # 3 A, 1 B -> -(0.75*log2(0.75) + 0.25*log2(0.25))
    expected = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
    assert shannon_entropy(["A", "A", "A", "B"]) == pytest.approx(expected, abs=1e-12)


def test_information_gain_exact_calculation() -> None:
    rows = [
        {"weather": "SUNNY", "wind": "LOW"},
        {"weather": "SUNNY", "wind": "HIGH"},
        {"weather": "RAINY", "wind": "LOW"},
        {"weather": "RAINY", "wind": "HIGH"},
    ]
    labels = ["YES", "YES", "NO", "NO"]
    # weather splits perfectly -> IG = H(S) = 1.0
    assert information_gain(rows, "weather", labels) == pytest.approx(1.0, abs=1e-12)
    # wind splits into 1 YES/1 NO and 1 YES/1 NO -> IG = 0.0
    assert information_gain(rows, "wind", labels) == pytest.approx(0.0, abs=1e-12)
    assert information_gain([], "weather", []) == 0.0

    with pytest.raises(ValueError):
        information_gain(rows[:2], "weather", labels)
    with pytest.raises(KeyError):
        information_gain(rows, "missing_attr", labels)


def test_discretize_continuous_and_series() -> None:
    labels = ["POOR", "MEDIUM", "RICH"]
    thresholds = [10.0, 25.0]
    assert discretize_continuous(-5.0, thresholds, labels) == "POOR"
    assert discretize_continuous(9.999, thresholds, labels) == "POOR"
    assert discretize_continuous(10.0, thresholds, labels) == "MEDIUM"
    assert discretize_continuous(24.9999, thresholds, labels) == "MEDIUM"
    assert discretize_continuous(25.0, thresholds, labels) == "RICH"
    assert discretize_continuous(1e-7, [0.0, 1e-6], labels) == "MEDIUM"

    # Single bin edge case
    assert discretize_continuous(42.5, [], ["ONLY"]) == "ONLY"

    # Invalid inputs
    with pytest.raises(ValueError):
        discretize_continuous(float("nan"), thresholds, labels)
    with pytest.raises(ValueError):
        discretize_continuous(5.0, [25.0, 10.0], labels)
    with pytest.raises(ValueError):
        discretize_continuous(5.0, thresholds, ["A", "B"])
    with pytest.raises(TypeError):
        discretize_continuous(True, thresholds, labels)  # type: ignore[arg-type]

    # Series discretization
    series_labels = ["LOW", "MID", "HIGH"]
    binned = discretize_series([0.0, 5.0, 10.0, 15.0, 20.0, 30.0], 3, series_labels)
    assert binned == ["LOW", "LOW", "MID", "MID", "HIGH", "HIGH"]

    # Constant series & small floats (no float-parsing bug)
    assert discretize_series([7.25, 7.25, 7.25], 3, series_labels) == ["LOW", "LOW", "LOW"]
    assert discretize_series([1e-9, 2e-9, 3e-9], 3, series_labels) == ["LOW", "MID", "HIGH"]
    assert discretize_series([], 3, series_labels) == []


# =============================================================================
# ID3 Tree Fitting, Tie-Breaking, Pruning, Tracing & Serialization
# =============================================================================


def test_id3_deterministic_tie_breaking() -> None:
    # Duplicate informative features: ghost_distance and life_status both split perfectly.
    # Canonical FeatureName order puts ghost_distance before life_status.
    samples = [
        (_fv(ghost=GhostDistanceBucket.CRITICAL, life=LifeStatusBucket.LOW), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, life=LifeStatusBucket.LOW), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.SAFE, life=LifeStatusBucket.HEALTHY), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE, life=LifeStatusBucket.HEALTHY), DecisionClass.EXPLORE_ASTAR),
    ]
    tree = ID3DecisionTree(tree_id="tie_split").fit(samples)
    assert tree.root is not None
    assert tree.root.split_attribute is FeatureName.GHOST_DISTANCE

    # Leaf class tie: 2 AGGRESSIVE_BID vs 2 EXPLORE_ASTAR on identical features.
    # Canonical DecisionClass order puts AGGRESSIVE_BID before EXPLORE_ASTAR.
    fv_same = _fv()
    leaf_tie_samples = [
        (fv_same, DecisionClass.EXPLORE_ASTAR),
        (fv_same, DecisionClass.AGGRESSIVE_BID),
        (fv_same, DecisionClass.EXPLORE_ASTAR),
        (fv_same, DecisionClass.AGGRESSIVE_BID),
    ]
    for _ in range(5):
        t = ID3DecisionTree().fit(leaf_tie_samples)
        trace = t.predict(fv_same)
        assert trace.predicted_class is DecisionClass.AGGRESSIVE_BID
        assert trace.confidence == pytest.approx(0.5)


def test_id3_prune_by_gain_clears_split_fields() -> None:
    # Root split on ghost_distance has IG = 1.0; inside SAFE, fog splits 3 vs 1 (lower gain).
    samples = [
        (_fv(ghost=GhostDistanceBucket.CRITICAL, fog=FogUncertaintyBucket.LOW), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, fog=FogUncertaintyBucket.HIGH), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, fog=FogUncertaintyBucket.LOW), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, fog=FogUncertaintyBucket.HIGH), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.LOW), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.LOW), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.LOW), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.HIGH), DecisionClass.HUNT_POWER),
    ]
    #Wait: inside SAFE, fog=LOW has 3 EXPLORE and fog=HIGH has 1 HUNT -> gain = H([3,1]) = 0.811.
    # Make fog=HIGH have 1 EXPLORE and 1 HUNT -> gain = H([4,1]) - 0.4*H([1,1]) = 0.722 - 0.4 = 0.322.
    samples.append(
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.HIGH), DecisionClass.EXPLORE_ASTAR)
    )
    tree = ID3DecisionTree().fit(samples, max_depth=5)
    assert tree.root is not None
    safe_child = tree.root.children[GhostDistanceBucket.SAFE.value]
    assert not safe_child.is_leaf
    assert safe_child.info_gain < 0.5

    tree.prune_by_gain(min_gain=0.5)
    assert not tree.root.is_leaf  # root IG ~ 0.991 >= 0.5
    pruned_safe = tree.root.children[GhostDistanceBucket.SAFE.value]
    assert pruned_safe.is_leaf
    assert pruned_safe.split_attribute is None
    assert pruned_safe.children == {}
    assert pruned_safe.info_gain == 0.0
    assert pruned_safe.prediction is DecisionClass.EXPLORE_ASTAR

    # Aggressive min_gain collapses entire tree to root leaf
    tree.prune_by_gain(min_gain=5.0)
    assert tree.root.is_leaf
    assert tree.root.children == {}
    assert tree.root.split_attribute is None


def test_id3_reduced_error_post_pruning() -> None:
    # Train set has spurious noise on fog_uncertainty inside SAFE; validation set favors EXPLORE_ASTAR.
    train_samples = [
        (_fv(ghost=GhostDistanceBucket.CRITICAL, fog=FogUncertaintyBucket.LOW), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, fog=FogUncertaintyBucket.HIGH), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, fog=FogUncertaintyBucket.LOW), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, fog=FogUncertaintyBucket.HIGH), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.LOW), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.LOW), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.LOW), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.HIGH), DecisionClass.HUNT_POWER),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.HIGH), DecisionClass.HUNT_POWER),
    ]
    tree = ID3DecisionTree().fit(train_samples, max_depth=5)
    assert tree.root is not None
    assert not tree.root.children[GhostDistanceBucket.SAFE.value].is_leaf

    val_samples = [
        (_fv(ghost=GhostDistanceBucket.CRITICAL, fog=FogUncertaintyBucket.LOW), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, fog=FogUncertaintyBucket.HIGH), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.LOW), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.HIGH), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE, fog=FogUncertaintyBucket.HIGH), DecisionClass.EXPLORE_ASTAR),
    ]
    tree.post_prune_validation(val_samples)

    # Root split stays (critical vs safe improves val accuracy from 3/5 to 5/5),
    # while SAFE subtree collapses to EXPLORE_ASTAR (improving 3/3 vs 1/3).
    assert not tree.root.is_leaf
    pruned_safe = tree.root.children[GhostDistanceBucket.SAFE.value]
    assert pruned_safe.is_leaf
    assert pruned_safe.prediction is DecisionClass.EXPLORE_ASTAR
    assert pruned_safe.children == {}


def test_id3_unseen_branch_fallback_and_trace() -> None:
    # Trained only on CRITICAL and SAFE (never sees NEAR), majority is FLEE_MINIMAX.
    samples = [
        (_fv(ghost=GhostDistanceBucket.CRITICAL), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.SAFE), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE), DecisionClass.EXPLORE_ASTAR),
    ]
    tree = ID3DecisionTree(tree_id="t1", generation=2, profile=BehaviorProfile.SURVIVOR).fit(samples)

    # Known branch trace
    known_trace = tree.predict(_fv(ghost=GhostDistanceBucket.SAFE))
    assert known_trace.tree_id == "t1"
    assert known_trace.generation == 2
    assert known_trace.profile is BehaviorProfile.SURVIVOR
    assert known_trace.predicted_class is DecisionClass.EXPLORE_ASTAR
    assert known_trace.confidence == pytest.approx(1.0)
    assert isinstance(known_trace.leaf_distribution, MappingProxyType)
    assert len(known_trace.steps) == 1
    step = known_trace.steps[0]
    assert step.attribute == FeatureName.GHOST_DISTANCE.value
    assert step.observed_value == GhostDistanceBucket.SAFE.value
    assert step.branch_taken == GhostDistanceBucket.SAFE.value
    assert step.operator == "=="
    assert step.split_value == GhostDistanceBucket.SAFE.value
    assert step.samples == 5
    assert step.info_gain > 0.9

    # Unseen branch NEAR falls back gracefully to root majority (FLEE_MINIMAX)
    unseen_trace = tree.predict(_fv(ghost=GhostDistanceBucket.NEAR))
    assert unseen_trace.predicted_class is DecisionClass.FLEE_MINIMAX
    assert unseen_trace.confidence == pytest.approx(0.6)
    assert unseen_trace.steps[-1].branch_taken == "FALLBACK"
    assert unseen_trace.steps[-1].operator == "fallback"


def test_id3_serialization_and_exports(tmp_path: Path) -> None:
    dataset = generate_synthetic_dataset(seed=7, samples_per_profile=144, profile=BehaviorProfile.PREDATOR)
    tree = ID3DecisionTree(tree_id="pred_v1", generation=3, profile=BehaviorProfile.PREDATOR).fit(dataset)

    # Dict round-trip
    raw_dict = tree.to_dict()
    restored = ID3DecisionTree.from_dict(raw_dict)
    assert restored.to_dict() == raw_dict
    assert restored.tree_id == "pred_v1"
    assert restored.generation == 3
    assert restored.profile is BehaviorProfile.PREDATOR

    # JSON file round-trip
    json_path = tmp_path / "models" / "predator.json"
    tree.save_json(json_path)
    loaded = ID3DecisionTree.load_json(json_path)
    assert loaded.to_dict() == raw_dict

    for fv, _ in dataset[:30]:
        assert loaded.predict(fv) == tree.predict(fv)

    # ASCII & Mermaid exports
    ascii_out = tree.export_ascii()
    assert "ID3DecisionTree(id=pred_v1, profile=PREDATOR, gen=3)" in ascii_out
    assert "LEAF " in ascii_out

    mermaid_out = tree.export_mermaid()
    assert mermaid_out.startswith("flowchart TD")
    assert "-->|" in mermaid_out
    assert "N0[" in mermaid_out


def test_tree_visual_payload_topology_and_traces() -> None:
    with pytest.raises(RuntimeError):
        ID3DecisionTree().export_graph_payload()
    with pytest.raises(RuntimeError):
        build_tree_visual_payload(ID3DecisionTree())

    # Multi-level tree:
    # Root splits on ghost_distance (CRITICAL -> leaf, SAFE -> splits on fog_uncertainty).
    # Unseen branch NEAR at root, and unseen branch HIGH inside SAFE (Wait: include LOW and MEDIUM-like?
    # Let's omit NEAR at root, and inside SAFE include LOW vs HIGH, or omit HIGH inside a depth-1 node).
    samples = [
        (_fv(ghost=GhostDistanceBucket.CRITICAL, life=LifeStatusBucket.LOW, fog=FogUncertaintyBucket.LOW), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, life=LifeStatusBucket.HEALTHY, fog=FogUncertaintyBucket.HIGH), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.SAFE, life=LifeStatusBucket.LOW, fog=FogUncertaintyBucket.LOW), DecisionClass.CONSERVATIVE_BID),
        (_fv(ghost=GhostDistanceBucket.SAFE, life=LifeStatusBucket.HEALTHY, fog=FogUncertaintyBucket.LOW), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.SAFE, life=LifeStatusBucket.HEALTHY, fog=FogUncertaintyBucket.LOW), DecisionClass.EXPLORE_ASTAR),
    ]
    tree = ID3DecisionTree(
        tree_id="vis_tree",
        generation=4,
        profile=BehaviorProfile.SURVIVOR,
    ).fit(samples, max_depth=5)
    assert tree.root is not None

    # 1. trace=None: all inactive, valid normalized coordinates in [0.03, 0.97]
    base_payload = tree.export_graph_payload(trace=None, agent_id="pacman_0", turn=12)
    assert base_payload == build_tree_visual_payload(tree, None, agent_id="pacman_0", turn=12)
    assert isinstance(base_payload, TreeVisualPayload)
    assert base_payload.tree_id == "vis_tree"
    assert base_payload.generation == 4
    assert base_payload.profile is BehaviorProfile.SURVIVOR
    assert base_payload.root_id == tree.root.node_id
    assert base_payload.agent_id == "pacman_0"
    assert base_payload.turn == 12
    assert base_payload.active_node_ids == ()
    assert base_payload.active_edge_keys == ()
    assert base_payload.predicted_class is None
    assert base_payload.confidence == 0.0
    assert base_payload.node_count == len(base_payload.nodes)
    assert base_payload.max_depth == 2

    for node in base_payload.nodes:
        assert isinstance(node, TreeVisualNode)
        assert not node.active
        assert 0.03 <= node.x <= 0.97
        assert 0.05 <= node.y <= 0.95
        assert 0.0 <= node.x <= 1.0
        assert 0.0 <= node.y <= 1.0
        expected_y = round(0.1 + 0.8 * (node.depth / max(1, base_payload.max_depth)), 6)
        assert node.y == pytest.approx(expected_y)

    leaf_xs = [n.x for n in base_payload.nodes if n.is_leaf]
    assert len(leaf_xs) >= 2
    assert leaf_xs == sorted(leaf_xs)
    assert len(set(leaf_xs)) == len(leaf_xs)

    for edge in base_payload.edges:
        assert isinstance(edge, TreeVisualEdge)
        assert not edge.active
        assert edge.edge_key == f"{edge.source_id}->{edge.target_id}"

    # 2. Normal 2-step root-to-leaf traced prediction
    fv_leaf = _fv(ghost=GhostDistanceBucket.SAFE, life=LifeStatusBucket.HEALTHY, fog=FogUncertaintyBucket.LOW)
    trace = tree.predict(fv_leaf)
    assert len(trace.steps) == 2
    assert trace.predicted_class is DecisionClass.EXPLORE_ASTAR

    traced_payload = tree.export_graph_payload(trace, agent_id="pacman_1", turn=25)
    safe_node = tree.root.children[GhostDistanceBucket.SAFE.value]
    healthy_leaf = safe_node.children[LifeStatusBucket.HEALTHY.value]
    expected_nodes = (tree.root.node_id, safe_node.node_id, healthy_leaf.node_id)
    expected_edges = (
        f"{tree.root.node_id}->{safe_node.node_id}",
        f"{safe_node.node_id}->{healthy_leaf.node_id}",
    )
    assert traced_payload.active_node_ids == expected_nodes
    assert traced_payload.active_edge_keys == expected_edges
    assert traced_payload.predicted_class is DecisionClass.EXPLORE_ASTAR
    assert traced_payload.confidence == pytest.approx(trace.confidence)
    assert traced_payload.agent_id == "pacman_1"
    assert traced_payload.turn == 25

    for node in traced_payload.nodes:
        assert node.active == (node.node_id in expected_nodes)
    for edge in traced_payload.edges:
        assert edge.active == (edge.edge_key in expected_edges)

    # 3. FALLBACK unseen branch trace at root (NEAR unseen)
    fallback_trace = tree.predict(_fv(ghost=GhostDistanceBucket.NEAR))
    assert fallback_trace.steps[-1].branch_taken == "FALLBACK"
    fb_payload = build_tree_visual_payload(tree, fallback_trace, agent_id="pacman_2", turn=30)
    assert fb_payload.active_node_ids == (tree.root.node_id,)
    assert fb_payload.active_edge_keys == ()
    assert fb_payload.predicted_class is fallback_trace.predicted_class
    assert fb_payload.confidence == pytest.approx(fallback_trace.confidence)
    assert sum(1 for n in fb_payload.nodes if n.active) == 1
    assert all(not e.active for e in fb_payload.edges)

    # 3b. FALLBACK unseen branch trace at depth 1 (root -> SAFE -> FALLBACK on wealth_tier=MEDIUM)
    mid_fb_samples = [
        (_fv(ghost=GhostDistanceBucket.CRITICAL, wealth=WealthTierBucket.POOR), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, wealth=WealthTierBucket.RICH), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.SAFE, wealth=WealthTierBucket.POOR), DecisionClass.CONSERVATIVE_BID),
        (_fv(ghost=GhostDistanceBucket.SAFE, wealth=WealthTierBucket.RICH), DecisionClass.AGGRESSIVE_BID),
        (_fv(ghost=GhostDistanceBucket.SAFE, wealth=WealthTierBucket.RICH), DecisionClass.AGGRESSIVE_BID),
    ]
    mid_tree = ID3DecisionTree(tree_id="mid_fb").fit(mid_fb_samples, max_depth=5)
    assert mid_tree.root is not None
    mid_safe = mid_tree.root.children[GhostDistanceBucket.SAFE.value]
    mid_fb_trace = mid_tree.predict(_fv(ghost=GhostDistanceBucket.SAFE, wealth=WealthTierBucket.MEDIUM))
    assert len(mid_fb_trace.steps) == 2
    assert mid_fb_trace.steps[0].branch_taken == GhostDistanceBucket.SAFE.value
    assert mid_fb_trace.steps[1].branch_taken == "FALLBACK"
    mid_fb_payload = mid_tree.export_graph_payload(mid_fb_trace)
    assert mid_fb_payload.active_node_ids == (mid_tree.root.node_id, mid_safe.node_id)
    assert mid_fb_payload.active_edge_keys == (f"{mid_tree.root.node_id}->{mid_safe.node_id}",)
    assert mid_fb_payload.predicted_class is DecisionClass.AGGRESSIVE_BID
    for node in mid_fb_payload.nodes:
        assert node.active == (node.node_id in (mid_tree.root.node_id, mid_safe.node_id))
    for edge in mid_fb_payload.edges:
        assert edge.active == (edge.edge_key == f"{mid_tree.root.node_id}->{mid_safe.node_id}")

    # 4. Stump tree (max_depth=0): single node, empty steps trace
    stump = ID3DecisionTree(tree_id="stump").fit(samples, max_depth=0)
    stump_trace = stump.predict(fv_leaf)
    stump_payload = stump.export_graph_payload(stump_trace)
    assert stump_payload.max_depth == 0
    assert stump_payload.node_count == 1
    assert stump_payload.active_node_ids == (0,)
    assert stump_payload.active_edge_keys == ()
    assert stump_payload.nodes[0].x == pytest.approx(0.5)
    assert stump_payload.nodes[0].y == pytest.approx(0.1)
    assert stump_payload.nodes[0].active is True

    # 5. dumps_contract JSON round-trip
    raw_json = dumps_contract(traced_payload)
    decoded = json.loads(raw_json)
    assert decoded["tree_id"] == "vis_tree"
    assert decoded["generation"] == 4
    assert decoded["profile"] == BehaviorProfile.SURVIVOR.value

    # 6. Zero cyclic GC references when building visual payloads
    import gc

    gc.disable()
    gc.collect()
    payload_gc = tree.export_graph_payload(trace=trace, agent_id="pacman_0", turn=10)
    del payload_gc
    collected = gc.collect()
    gc.enable()
    assert collected == 0
    assert decoded["active_node_ids"] == list(expected_nodes)
    assert decoded["active_edge_keys"] == list(expected_edges)
    assert decoded["predicted_class"] == DecisionClass.EXPLORE_ASTAR.value
    assert decoded["confidence"] == pytest.approx(trace.confidence)
    assert decoded["agent_id"] == "pacman_1"
    assert decoded["turn"] == 25
    assert len(decoded["nodes"]) == traced_payload.node_count
    assert len(decoded["edges"]) == len(traced_payload.edges)


def test_tree_visual_payload_tidy_layout_non_overlapping_separation() -> None:
    import gc

    def _assert_tidy_invariants(tree: ID3DecisionTree) -> TreeVisualPayload:
        gc.disable()
        gc.collect()
        payload = tree.export_graph_payload()
        collected = gc.collect()
        gc.enable()
        assert collected == 0

        leaves = [n for n in payload.nodes if n.is_leaf]
        leaf_count = len(leaves)
        assert leaf_count >= 2

        leaf_xs = [n.x for n in leaves]
        assert leaf_xs == sorted(leaf_xs)
        assert len(set(leaf_xs)) == len(leaf_xs)

        by_depth: dict[int, list[TreeVisualNode]] = {}
        nodes_by_id: dict[int, TreeVisualNode] = {}
        children_by_parent: dict[int, list[TreeVisualNode]] = {}
        for node in payload.nodes:
            assert 0.03 <= node.x <= 0.97
            assert 0.0 <= node.y <= 1.0
            by_depth.setdefault(node.depth, []).append(node)
            nodes_by_id[node.node_id] = node
            if node.parent_id is not None:
                children_by_parent.setdefault(node.parent_id, []).append(node)

        min_norm_sep = 0.94 / max(1, leaf_count - 1)
        min_safe_sep = 1.0 / (leaf_count + 4)
        canvas_w = max(900, leaf_count * 135)
        pad_x = 80.0
        box_w = 122.0

        for level_nodes in by_depth.values():
            ordered = sorted(level_nodes, key=lambda n: n.x)
            for idx in range(len(ordered) - 1):
                dx = ordered[idx + 1].x - ordered[idx].x
                assert dx >= min_norm_sep - 1e-6
                assert dx >= min_safe_sep - 1e-6
                assert dx * canvas_w > box_w
                assert (dx / 0.94) * (canvas_w - 2.0 * pad_x) > box_w

        for parent_id, children in children_by_parent.items():
            parent_node = nodes_by_id[parent_id]
            min_child_x = min(c.x for c in children)
            max_child_x = max(c.x for c in children)
            assert parent_node.x == pytest.approx((min_child_x + max_child_x) / 2.0, abs=1e-5)

        return payload

    # 1. Small multi-depth asymmetric tree (depth 3)
    small_samples = [
        (_fv(ghost=GhostDistanceBucket.CRITICAL, life=LifeStatusBucket.LOW), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.CRITICAL, life=LifeStatusBucket.HEALTHY), DecisionClass.HUNT_POWER),
        (_fv(ghost=GhostDistanceBucket.NEAR, life=LifeStatusBucket.LOW), DecisionClass.FLEE_MINIMAX),
        (_fv(ghost=GhostDistanceBucket.NEAR, life=LifeStatusBucket.HEALTHY, wealth=WealthTierBucket.POOR), DecisionClass.EXPLORE_ASTAR),
        (_fv(ghost=GhostDistanceBucket.NEAR, life=LifeStatusBucket.HEALTHY, wealth=WealthTierBucket.RICH), DecisionClass.AGGRESSIVE_BID),
        (_fv(ghost=GhostDistanceBucket.SAFE), DecisionClass.EXPLORE_ASTAR),
    ]
    small_tree = ID3DecisionTree(tree_id="small_tidy").fit(small_samples, max_depth=5)
    small_payload = _assert_tidy_invariants(small_tree)
    assert small_payload.max_depth == 3

    # 2. Constructed depth-5 tree with 25-36 leaves (both siblings and cousins across depths)
    def _label_depth5(fv: FeatureVector) -> DecisionClass:
        if fv.ghost_distance is GhostDistanceBucket.CRITICAL:
            if fv.life_status is LifeStatusBucket.LOW:
                return DecisionClass.FLEE_MINIMAX
            if fv.wealth_tier is WealthTierBucket.POOR:
                return DecisionClass.FLEE_MINIMAX
            if fv.wealth_tier is WealthTierBucket.MEDIUM:
                return DecisionClass.HUNT_POWER if fv.fog_uncertainty is FogUncertaintyBucket.HIGH else DecisionClass.FLEE_MINIMAX
            if fv.auction_item_type is ItemCategory.NONE:
                return DecisionClass.HUNT_POWER if fv.fog_uncertainty is FogUncertaintyBucket.LOW else DecisionClass.FLEE_MINIMAX
            if fv.auction_item_type is ItemCategory.OFFENSIVE:
                return DecisionClass.AGGRESSIVE_BID if fv.fog_uncertainty is FogUncertaintyBucket.LOW else DecisionClass.HUNT_POWER
            if fv.auction_item_type is ItemCategory.SURVIVAL:
                return DecisionClass.CONSERVATIVE_BID if fv.fog_uncertainty is FogUncertaintyBucket.LOW else DecisionClass.FLEE_MINIMAX
            return DecisionClass.EXPLORE_ASTAR if fv.fog_uncertainty is FogUncertaintyBucket.LOW else DecisionClass.CONSERVATIVE_BID

        if fv.ghost_distance is GhostDistanceBucket.NEAR:
            if fv.life_status is LifeStatusBucket.LOW:
                return DecisionClass.CONSERVATIVE_BID if fv.wealth_tier is WealthTierBucket.RICH else DecisionClass.FLEE_MINIMAX
            if fv.wealth_tier is WealthTierBucket.POOR:
                return DecisionClass.EXPLORE_ASTAR
            if fv.wealth_tier is WealthTierBucket.MEDIUM:
                return DecisionClass.EXPLORE_ASTAR if fv.auction_item_type is ItemCategory.NONE else DecisionClass.CONSERVATIVE_BID
            if fv.auction_item_type in (ItemCategory.OFFENSIVE, ItemCategory.SURVIVAL):
                return DecisionClass.AGGRESSIVE_BID
            return DecisionClass.HUNT_POWER if fv.fog_uncertainty is FogUncertaintyBucket.HIGH else DecisionClass.EXPLORE_ASTAR

        if fv.wealth_tier is WealthTierBucket.POOR:
            return DecisionClass.EXPLORE_ASTAR
        if fv.wealth_tier is WealthTierBucket.MEDIUM:
            return DecisionClass.CONSERVATIVE_BID
        if fv.auction_item_type is ItemCategory.NONE:
            return DecisionClass.HUNT_POWER if fv.life_status is LifeStatusBucket.HEALTHY else DecisionClass.EXPLORE_ASTAR
        return DecisionClass.AGGRESSIVE_BID

    deep_samples: list[tuple[FeatureVector, DecisionClass]] = []
    for ghost in GhostDistanceBucket:
        for life in LifeStatusBucket:
            for wealth in WealthTierBucket:
                for auction in ItemCategory:
                    for fog in FogUncertaintyBucket:
                        fv = _fv(ghost=ghost, life=life, wealth=wealth, auction=auction, fog=fog)
                        deep_samples.append((fv, _label_depth5(fv)))

    deep_tree = ID3DecisionTree(
        tree_id="deep_tidy_d5",
        generation=3,
        profile=BehaviorProfile.PREDATOR,
    ).fit(deep_samples, max_depth=5, min_samples_split=2, min_gain=0.0)
    deep_payload = _assert_tidy_invariants(deep_tree)
    deep_leaf_count = sum(1 for n in deep_payload.nodes if n.is_leaf)
    assert deep_payload.max_depth == 5
    assert 25 <= deep_leaf_count <= 36


# =============================================================================
# Synthetic Data, ROI Relabeling & EvolutionPipeline
# =============================================================================


def test_synthetic_dataset_covers_all_profiles_features_and_classes() -> None:
    for prof in BehaviorProfile:
        ds = generate_synthetic_dataset(seed=42, samples_per_profile=200, profile=prof)
        assert len(ds) == 200
        classes_seen = {lbl for _, lbl in ds}
        assert classes_seen == set(DecisionClass)

        ghosts = {fv.ghost_distance for fv, _ in ds}
        lives = {fv.life_status for fv, _ in ds}
        wealths = {fv.wealth_tier for fv, _ in ds}
        auctions = {fv.auction_item_type for fv, _ in ds}
        fogs = {fv.fog_uncertainty for fv, _ in ds}
        assert ghosts == set(GhostDistanceBucket)
        assert lives == set(LifeStatusBucket)
        assert wealths == set(WealthTierBucket)
        assert auctions == set(ItemCategory)
        assert fogs == set(FogUncertaintyBucket)


def test_relabel_decision_by_roi_cases() -> None:
    def _rec(
        orig: DecisionClass,
        roi: float,
        pre: float = 100.0,
        post: float = 100.0,
        ghost: GhostDistanceBucket = GhostDistanceBucket.SAFE,
        wealth: WealthTierBucket = WealthTierBucket.MEDIUM,
        life: LifeStatusBucket = LifeStatusBucket.HEALTHY,
        auction: ItemCategory = ItemCategory.OFFENSIVE,
    ) -> DecisionLogRecord:
        return DecisionLogRecord(
            match_id="m1",
            generation=0,
            turn=10,
            agent_id="a1",
            profile=BehaviorProfile.BALANCED,
            features=_fv(ghost=ghost, life=life, wealth=wealth, auction=auction),
            original_decision=orig,
            adjusted_decision=orig,
            was_relabeled=False,
            pre_score=pre,
            post_score=post,
            realized_roi=roi,
            item_type=ItemType.POWER_PELLET if auction is not ItemCategory.NONE else None,
        )

    # 1. Negative ROI on AGGRESSIVE_BID -> CONSERVATIVE_BID (non-CRITICAL) or FLEE_MINIMAX (CRITICAL)
    r1 = relabel_decision_by_roi(_rec(DecisionClass.AGGRESSIVE_BID, roi=-8.0, ghost=GhostDistanceBucket.SAFE))
    assert r1.adjusted_decision is DecisionClass.CONSERVATIVE_BID
    assert r1.was_relabeled is True

    r2 = relabel_decision_by_roi(_rec(DecisionClass.AGGRESSIVE_BID, roi=-8.0, ghost=GhostDistanceBucket.CRITICAL))
    assert r2.adjusted_decision is DecisionClass.FLEE_MINIMAX
    assert r2.was_relabeled is True

    # 2. Positive ROI on CONSERVATIVE_BID when RICH -> AGGRESSIVE_BID
    r3 = relabel_decision_by_roi(_rec(DecisionClass.CONSERVATIVE_BID, roi=12.0, wealth=WealthTierBucket.RICH))
    assert r3.adjusted_decision is DecisionClass.AGGRESSIVE_BID
    assert r3.was_relabeled is True

    # 3. Negative score delta in CRITICAL ghost -> FLEE_MINIMAX
    r4 = relabel_decision_by_roi(
        _rec(DecisionClass.EXPLORE_ASTAR, roi=0.0, pre=100.0, post=85.0, ghost=GhostDistanceBucket.CRITICAL, auction=ItemCategory.NONE)
    )
    assert r4.adjusted_decision is DecisionClass.FLEE_MINIMAX
    assert r4.was_relabeled is True

    # 4. Positive hunt ROI when HUNT_POWER or CRITICAL -> HUNT_POWER
    r5 = relabel_decision_by_roi(
        _rec(DecisionClass.HUNT_POWER, roi=20.0, pre=100.0, post=125.0, ghost=GhostDistanceBucket.NEAR, auction=ItemCategory.NONE)
    )
    assert r5.adjusted_decision is DecisionClass.HUNT_POWER
    assert r5.was_relabeled is False

    r6 = relabel_decision_by_roi(
        _rec(DecisionClass.EXPLORE_ASTAR, roi=20.0, pre=100.0, post=125.0, ghost=GhostDistanceBucket.CRITICAL, auction=ItemCategory.NONE)
    )
    assert r6.adjusted_decision is DecisionClass.HUNT_POWER
    assert r6.was_relabeled is True


def test_evolution_pipeline_top_quartile_filtering_and_emergent_profiles() -> None:
    # Build two matches:
    # Match 1 uses explicit top_quartile_agent_ids = ("a_pred",)
    # Match 2 omits top_quartile_agent_ids to test standings top-25% fallback ("b_surv")
    standings_m1 = (
        AgentMatchStanding(1, "a_pred", BehaviorProfile.PREDATOR, 80.0, 200, 3, 170.0),
        AgentMatchStanding(2, "a_spec", BehaviorProfile.SPECULATOR, 60.0, 180, 2, 134.0),
        AgentMatchStanding(3, "a_surv", BehaviorProfile.SURVIVOR, 40.0, 150, 1, 95.0),
        AgentMatchStanding(4, "a_bal", BehaviorProfile.BALANCED, 20.0, 100, 0, 50.0),
    )
    summary_m1 = MatchSummary(
        match_id="m1",
        generation=0,
        seed=1,
        layout_name="arena",
        total_turns=200,
        winner_id="a_pred",
        top_quartile_agent_ids=("a_pred",),
        standings=standings_m1,
    )

    standings_m2 = (
        AgentMatchStanding(1, "b_surv", BehaviorProfile.SURVIVOR, 70.0, 250, 3, 175.0),
        AgentMatchStanding(2, "b_pred", BehaviorProfile.PREDATOR, 50.0, 150, 2, 115.0),
        AgentMatchStanding(3, "b_spec", BehaviorProfile.SPECULATOR, 30.0, 120, 1, 76.0),
        AgentMatchStanding(4, "b_bal", BehaviorProfile.BALANCED, 10.0, 80, 0, 34.0),
    )
    summary_m2 = MatchSummary(
        match_id="m2",
        generation=0,
        seed=2,
        layout_name="arena",
        total_turns=250,
        winner_id="b_surv",
        top_quartile_agent_ids=(),
        standings=standings_m2,
    )

    logs: list[DecisionLogRecord] = []
    # Top-25% predator records (positive hunt ROI) + bottom-75% records (should be excluded!)
    for turn in range(10):
        logs.append(
            DecisionLogRecord(
                match_id="m1",
                generation=0,
                turn=turn,
                agent_id="a_pred",
                profile=BehaviorProfile.PREDATOR,
                features=_fv(ghost=GhostDistanceBucket.CRITICAL, life=LifeStatusBucket.HEALTHY, wealth=WealthTierBucket.RICH),
                original_decision=DecisionClass.EXPLORE_ASTAR,
                adjusted_decision=DecisionClass.EXPLORE_ASTAR,
                was_relabeled=False,
                pre_score=100.0,
                post_score=130.0,
                realized_roi=25.0,
            )
        )
        # Non-top agent log that MUST be filtered out
        logs.append(
            DecisionLogRecord(
                match_id="m1",
                generation=0,
                turn=turn,
                agent_id="a_bal",
                profile=BehaviorProfile.BALANCED,
                features=_fv(ghost=GhostDistanceBucket.SAFE),
                original_decision=DecisionClass.FLEE_MINIMAX,
                adjusted_decision=DecisionClass.FLEE_MINIMAX,
                was_relabeled=False,
                pre_score=50.0,
                post_score=40.0,
                realized_roi=-10.0,
            )
        )
        # Top-25% survivor in m2
        logs.append(
            DecisionLogRecord(
                match_id="m2",
                generation=0,
                turn=turn,
                agent_id="b_surv",
                profile=BehaviorProfile.SURVIVOR,
                features=_fv(ghost=GhostDistanceBucket.CRITICAL, life=LifeStatusBucket.LOW, wealth=WealthTierBucket.POOR),
                original_decision=DecisionClass.EXPLORE_ASTAR,
                adjusted_decision=DecisionClass.EXPLORE_ASTAR,
                was_relabeled=False,
                pre_score=120.0,
                post_score=105.0,
                realized_roi=-5.0,
            )
        )

    pipeline = EvolutionPipeline(seed=99)
    trees, relabeled_logs = pipeline.evolve_generation(
        generation=1,
        summaries=[summary_m1, summary_m2],
        decision_logs=logs,
    )

    assert isinstance(trees, MappingProxyType)
    assert set(trees.keys()) == set(BehaviorProfile)
    for prof, tree in trees.items():
        assert isinstance(tree, DecisionTreeProtocol)
        assert tree.generation == 1
        assert tree.profile is prof

    # Strictly only top-25% agent logs were retained & relabeled
    retained_agents = {(rec.match_id, rec.agent_id) for rec in relabeled_logs}
    assert retained_agents == {("m1", "a_pred"), ("m2", "b_surv")}
    assert len(relabeled_logs) == 20
    assert all(rec.was_relabeled for rec in relabeled_logs)
    assert all(
        rec.adjusted_decision is DecisionClass.HUNT_POWER
        for rec in relabeled_logs
        if rec.agent_id == "a_pred"
    )
    assert all(
        rec.adjusted_decision is DecisionClass.FLEE_MINIMAX
        for rec in relabeled_logs
        if rec.agent_id == "b_surv"
    )

    # Verify emergent behavioral differentiation across profiles
    critical_healthy_rich = _fv(
        ghost=GhostDistanceBucket.CRITICAL,
        life=LifeStatusBucket.HEALTHY,
        wealth=WealthTierBucket.RICH,
        auction=ItemCategory.NONE,
        fog=FogUncertaintyBucket.LOW,
    )
    near_healthy_rich_off = _fv(
        ghost=GhostDistanceBucket.NEAR,
        life=LifeStatusBucket.HEALTHY,
        wealth=WealthTierBucket.RICH,
        auction=ItemCategory.OFFENSIVE,
        fog=FogUncertaintyBucket.HIGH,
    )
    assert trees[BehaviorProfile.PREDATOR].predict(critical_healthy_rich).predicted_class is DecisionClass.HUNT_POWER
    assert trees[BehaviorProfile.SPECULATOR].predict(critical_healthy_rich).predicted_class is DecisionClass.FLEE_MINIMAX
    assert trees[BehaviorProfile.SURVIVOR].predict(critical_healthy_rich).predicted_class is DecisionClass.FLEE_MINIMAX
    assert trees[BehaviorProfile.SPECULATOR].predict(near_healthy_rich_off).predicted_class is DecisionClass.AGGRESSIVE_BID
    assert trees[BehaviorProfile.SURVIVOR].predict(near_healthy_rich_off).predicted_class is DecisionClass.CONSERVATIVE_BID


def test_id3_fit_constraints_and_empty_evolution() -> None:
    ds = generate_synthetic_dataset(seed=11, samples_per_profile=144, profile=BehaviorProfile.BALANCED)
    stump = ID3DecisionTree().fit(ds, max_depth=0)
    assert stump.root is not None
    assert stump.root.is_leaf
    assert stump.root.children == {}

    small_tree = ID3DecisionTree().fit(ds, max_depth=5, min_samples_split=1000)
    assert small_tree.root is not None
    assert small_tree.root.is_leaf

    with pytest.raises(ValueError):
        ID3DecisionTree().fit([])
    with pytest.raises(RuntimeError):
        ID3DecisionTree().predict(_fv())

    pipeline = EvolutionPipeline(seed=123)
    trees, logs = pipeline.evolve_generation(generation=0, summaries=[], decision_logs=[])
    assert logs == ()
    assert set(trees.keys()) == set(BehaviorProfile)
    for prof, tree in trees.items():
        assert isinstance(tree, DecisionTreeProtocol)
        trace = tree.predict(_fv())
        assert trace.profile is prof
        assert trace.generation == 0

    import math
    with pytest.raises(ValueError):
        EvolutionPipeline(min_gain=math.nan)
    t_nan = ID3DecisionTree()
    with pytest.raises(ValueError):
        t_nan.fit([(_fv(), DecisionClass.EXPLORE_ASTAR)], min_gain=math.nan)
    with pytest.raises(ValueError):
        t_nan.prune_by_gain(math.nan)


# =============================================================================
# AST Import-Isolation Guard
# =============================================================================


def test_brain_ast_import_isolation() -> None:
    brain_dir = Path(__file__).resolve().parent
    forbidden_roots = {"engine", "market", "telemetry", "agents", "arena", "main"}
    allowed_roots = set(sys.stdlib_module_names) | {"core", "brain", "numpy", "pytest"}

    py_files = sorted(brain_dir.glob("*.py"))
    assert py_files, "Expected Python files in brain/"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in forbidden_roots, (
                        f"{py_file.name} imports forbidden package {alias.name!r}"
                    )
                    if py_file.name != "test_brain.py":
                        assert top_pkg in allowed_roots - {"pytest"}, (
                            f"{py_file.name} imports unapproved package {alias.name!r}"
                        )
                    else:
                        assert top_pkg in allowed_roots, (
                            f"{py_file.name} imports unapproved package {alias.name!r}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                module = node.module or ""
                top_pkg = module.split(".")[0]
                assert top_pkg not in forbidden_roots, (
                    f"{py_file.name} imports from forbidden package {module!r}"
                )
                if top_pkg == "core":
                    assert module == "core.contracts", (
                        f"{py_file.name} may only import core.contracts, got {module!r}"
                    )
                elif py_file.name != "test_brain.py":
                    assert top_pkg in allowed_roots - {"pytest"}, (
                        f"{py_file.name} imports unapproved module {module!r}"
                    )
                else:
                    assert top_pkg in allowed_roots, (
                        f"{py_file.name} imports unapproved module {module!r}"
                    )
