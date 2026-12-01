"""Lane 3 (brain): ID3 decision trees, entropy metrics, and ROI evolution pipeline."""

from __future__ import annotations

from brain.entropy import (
    discretize_continuous,
    discretize_series,
    information_gain,
    shannon_entropy,
)
from brain.evolution import (
    EvolutionPipeline,
    generate_synthetic_dataset,
    relabel_decision_by_roi,
)
from brain.id3 import ID3DecisionTree, ID3Node, build_tree_visual_payload

__all__ = [
    "EvolutionPipeline",
    "ID3DecisionTree",
    "ID3Node",
    "build_tree_visual_payload",
    "discretize_continuous",
    "discretize_series",
    "generate_synthetic_dataset",
    "information_gain",
    "relabel_decision_by_roi",
    "shannon_entropy",
]
