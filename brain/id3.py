"""ID3 Decision Tree classifier with deterministic tie-breaking, pruning, and traces."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.contracts import (
    BehaviorProfile,
    DecisionClass,
    DecisionStepTrace,
    FeatureName,
    FeatureVector,
    ID3DecisionTrace,
    TreeVisualEdge,
    TreeVisualNode,
    TreeVisualPayload,
)

from brain.entropy import information_gain, shannon_entropy

CANONICAL_FEATURES: tuple[FeatureName, ...] = tuple(FeatureName)
CANONICAL_CLASSES: tuple[DecisionClass, ...] = tuple(DecisionClass)


def _canonical_class_counts(labels: Sequence[str]) -> tuple[dict[str, int], DecisionClass]:
    """Count class labels and pick majority class with canonical tie-breaking."""
    counts = Counter(labels)
    ordered_counts: dict[str, int] = {}
    best_class = CANONICAL_CLASSES[0]
    best_count = -1

    for cls in CANONICAL_CLASSES:
        c = counts.get(cls.value, 0)
        if c > 0:
            ordered_counts[cls.value] = c
        if c > best_count:
            best_count = c
            best_class = cls

    return ordered_counts, best_class


@dataclass(slots=True)
class ID3Node:
    """Node in an ID3 decision tree supporting multi-way categorical splits."""

    node_id: int
    is_leaf: bool
    majority_class: DecisionClass
    prediction: DecisionClass | None = None
    split_attribute: FeatureName | None = None
    children: dict[str, ID3Node] = field(default_factory=dict)
    entropy: float = 0.0
    info_gain: float = 0.0
    samples: int = 0
    depth: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)

    def collapse_to_leaf(self) -> None:
        """Convert this subtree into a majority-class leaf, clearing split/child state."""
        self.is_leaf = True
        self.split_attribute = None
        self.children.clear()
        self.info_gain = 0.0
        self.prediction = self.majority_class

    def to_dict(self) -> dict[str, Any]:
        """Serialize node and its subtree into a JSON-compatible dictionary."""
        return {
            "node_id": self.node_id,
            "is_leaf": self.is_leaf,
            "majority_class": self.majority_class.value,
            "prediction": self.prediction.value if self.prediction is not None else None,
            "split_attribute": (
                self.split_attribute.value if self.split_attribute is not None else None
            ),
            "entropy": self.entropy,
            "info_gain": self.info_gain,
            "samples": self.samples,
            "depth": self.depth,
            "class_counts": dict(self.class_counts),
            "children": {
                branch: child.to_dict()
                for branch, child in sorted(self.children.items())
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ID3Node:
        """Reconstruct an ID3Node subtree from a serialized dictionary."""
        pred_raw = data.get("prediction")
        split_raw = data.get("split_attribute")
        children_raw = data.get("children", {})
        class_counts_raw = data.get("class_counts", {})

        return cls(
            node_id=int(data["node_id"]),
            is_leaf=bool(data["is_leaf"]),
            majority_class=DecisionClass(str(data["majority_class"])),
            prediction=(
                DecisionClass(str(pred_raw)) if pred_raw is not None else None
            ),
            split_attribute=(
                FeatureName(str(split_raw)) if split_raw is not None else None
            ),
            children={
                str(branch): cls.from_dict(child_data)
                for branch, child_data in sorted(children_raw.items())
            },
            entropy=float(data["entropy"]),
            info_gain=float(data["info_gain"]),
            samples=int(data["samples"]),
            depth=int(data["depth"]),
            class_counts={str(k): int(v) for k, v in class_counts_raw.items()},
        )


class ID3DecisionTree:
    """Trainable, prunable, and explainable ID3 decision tree implementing DecisionTreeProtocol."""

    def __init__(
        self,
        tree_id: str | None = None,
        generation: int = 0,
        profile: BehaviorProfile = BehaviorProfile.BALANCED,
        root: ID3Node | None = None,
    ) -> None:
        self._generation = int(generation)
        self._profile = BehaviorProfile(profile)
        self._tree_id = (
            tree_id
            if tree_id is not None
            else f"{self._profile.value.lower()}_gen{self._generation}"
        )
        self._root = root
        self._next_node_id = 0
        self._trace_cache: dict[FeatureVector, ID3DecisionTrace] = {}

    @property
    def tree_id(self) -> str:
        return self._tree_id

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def profile(self) -> BehaviorProfile:
        return self._profile

    @property
    def root(self) -> ID3Node | None:
        return self._root

    def _allocate_node_id(self) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        return nid

    def fit(
        self,
        samples: Sequence[tuple[FeatureVector, DecisionClass]],
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_gain: float = 0.0,
    ) -> ID3DecisionTree:
        """Fit the ID3 tree from scratch using Shannon entropy and information gain."""
        if not samples:
            raise ValueError("Cannot fit ID3DecisionTree on empty samples")
        if max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {max_depth}")
        if min_samples_split < 1:
            raise ValueError(
                f"min_samples_split must be >= 1, got {min_samples_split}"
            )
        if not math.isfinite(min_gain) or min_gain < 0.0:
            raise ValueError(f"min_gain must be finite and >= 0.0, got {min_gain}")

        rows = [fv.to_dict() for fv, _ in samples]
        labels = [DecisionClass(lbl).value for _, lbl in samples]

        self._next_node_id = 0
        self._root = self._build_subtree(
            rows=rows,
            labels=labels,
            available_features=CANONICAL_FEATURES,
            depth=0,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_gain=min_gain,
        )
        self._trace_cache.clear()
        return self

    def _build_subtree(
        self,
        rows: list[dict[str, str]],
        labels: list[str],
        available_features: tuple[FeatureName, ...],
        depth: int,
        max_depth: int,
        min_samples_split: int,
        min_gain: float,
    ) -> ID3Node:
        node_id = self._allocate_node_id()
        num_samples = len(labels)
        class_counts, majority_class = _canonical_class_counts(labels)
        entropy = shannon_entropy(labels)

        if (
            entropy == 0.0
            or depth >= max_depth
            or num_samples < min_samples_split
            or not available_features
        ):
            return ID3Node(
                node_id=node_id,
                is_leaf=True,
                majority_class=majority_class,
                prediction=majority_class,
                split_attribute=None,
                children={},
                entropy=entropy,
                info_gain=0.0,
                samples=num_samples,
                depth=depth,
                class_counts=class_counts,
            )

        best_attr: FeatureName | None = None
        best_gain = -1.0

        for attr in available_features:
            gain = information_gain(rows, attr.value, labels)
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_attr = attr

        if best_attr is None or best_gain <= 1e-12 or best_gain < min_gain:
            return ID3Node(
                node_id=node_id,
                is_leaf=True,
                majority_class=majority_class,
                prediction=majority_class,
                split_attribute=None,
                children={},
                entropy=entropy,
                info_gain=0.0,
                samples=num_samples,
                depth=depth,
                class_counts=class_counts,
            )

        partitions_rows: dict[str, list[dict[str, str]]] = {}
        partitions_labels: dict[str, list[str]] = {}
        attr_key = best_attr.value
        for row, label in zip(rows, labels):
            val = row[attr_key]
            partitions_rows.setdefault(val, []).append(row)
            partitions_labels.setdefault(val, []).append(label)

        remaining_features = tuple(
            f for f in available_features if f is not best_attr
        )
        children: dict[str, ID3Node] = {}
        for branch_val in sorted(partitions_rows.keys()):
            children[branch_val] = self._build_subtree(
                rows=partitions_rows[branch_val],
                labels=partitions_labels[branch_val],
                available_features=remaining_features,
                depth=depth + 1,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_gain=min_gain,
            )

        return ID3Node(
            node_id=node_id,
            is_leaf=False,
            majority_class=majority_class,
            prediction=None,
            split_attribute=best_attr,
            children=children,
            entropy=entropy,
            info_gain=best_gain,
            samples=num_samples,
            depth=depth,
            class_counts=class_counts,
        )

    def prune_by_gain(self, min_gain: float) -> ID3DecisionTree:
        """Bottom-up collapse of subtrees whose split info_gain < min_gain."""
        if not math.isfinite(min_gain) or min_gain < 0.0:
            raise ValueError(f"min_gain must be finite and >= 0.0, got {min_gain}")
        if self._root is None:
            return self
        self._prune_gain_recursive(self._root, min_gain)
        self._trace_cache.clear()
        return self

    def _prune_gain_recursive(self, node: ID3Node, min_gain: float) -> None:
        if node.is_leaf:
            return
        for child in node.children.values():
            self._prune_gain_recursive(child, min_gain)
        if node.info_gain < min_gain:
            node.collapse_to_leaf()

    def post_prune_validation(
        self,
        val_samples: Sequence[tuple[FeatureVector, DecisionClass]],
    ) -> ID3DecisionTree:
        """Bottom-up reduced-error pruning using a held-out validation set."""
        if self._root is None or not val_samples:
            return self
        self._rep_prune_recursive(self._root, list(val_samples))
        self._trace_cache.clear()
        return self

    def _rep_prune_recursive(
        self,
        node: ID3Node,
        node_val_samples: list[tuple[FeatureVector, DecisionClass]],
    ) -> int:
        if node.is_leaf:
            return sum(1 for _, label in node_val_samples if label == node.majority_class)

        if node.split_attribute is None:
            node.collapse_to_leaf()
            return sum(1 for _, label in node_val_samples if label == node.majority_class)
        grouped: dict[str, list[tuple[FeatureVector, DecisionClass]]] = {}
        for features, label in node_val_samples:
            val = features.get(node.split_attribute)
            grouped.setdefault(val, []).append((features, label))

        subtree_correct = 0
        for branch_val, child in node.children.items():
            subtree_correct += self._rep_prune_recursive(
                child, grouped.get(branch_val, [])
            )

        for branch_val, unseen_samples in grouped.items():
            if branch_val not in node.children:
                subtree_correct += sum(
                    1 for _, label in unseen_samples if label == node.majority_class
                )

        if node_val_samples:
            leaf_correct = sum(
                1 for _, label in node_val_samples if label == node.majority_class
            )
            if leaf_correct >= subtree_correct:
                node.collapse_to_leaf()
                return leaf_correct

        return subtree_correct

    def predict(self, features: FeatureVector) -> ID3DecisionTrace:
        """Walk root-to-leaf, recording DecisionStepTrace and handling unseen branches."""
        if self._root is None:
            raise RuntimeError("ID3DecisionTree must be fitted before calling predict")

        cached = self._trace_cache.get(features)
        if cached is not None:
            return cached

        steps: list[DecisionStepTrace] = []
        node = self._root

        while not node.is_leaf:
            attr = node.split_attribute
            if attr is None:
                break
            observed = features.get(attr)
            if observed in node.children:
                steps.append(
                    DecisionStepTrace(
                        node_id=node.node_id,
                        attribute=attr.value,
                        observed_value=observed,
                        branch_taken=observed,
                        entropy=node.entropy,
                        samples=node.samples,
                        info_gain=node.info_gain,
                        operator="==",
                        split_value=observed,
                    )
                )
                node = node.children[observed]
            else:
                steps.append(
                    DecisionStepTrace(
                        node_id=node.node_id,
                        attribute=attr.value,
                        observed_value=observed,
                        branch_taken="FALLBACK",
                        entropy=node.entropy,
                        samples=node.samples,
                        info_gain=node.info_gain,
                        operator="fallback",
                        split_value=node.majority_class.value,
                    )
                )
                break

        predicted_class = (
            node.prediction
            if node.is_leaf and node.prediction is not None
            else node.majority_class
        )
        total = sum(node.class_counts.values())
        confidence = (
            round(node.class_counts.get(predicted_class.value, 0) / total, 6)
            if total > 0
            else 0.0
        )

        trace = ID3DecisionTrace(
            tree_id=self._tree_id,
            generation=self._generation,
            profile=self._profile,
            features=features,
            steps=tuple(steps),
            predicted_class=predicted_class,
            confidence=confidence,
            leaf_distribution=node.class_counts,
        )
        self._trace_cache[features] = trace
        return trace

    def to_dict(self) -> dict[str, Any]:
        """Serialize tree metadata and node hierarchy to a JSON-compatible dict."""
        return {
            "tree_id": self._tree_id,
            "generation": self._generation,
            "profile": self._profile.value,
            "root": self._root.to_dict() if self._root is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ID3DecisionTree:
        """Reconstruct an ID3DecisionTree from a serialized dictionary."""
        root_data = data.get("root")
        root = ID3Node.from_dict(root_data) if root_data is not None else None
        tree = cls(
            tree_id=str(data["tree_id"]),
            generation=int(data["generation"]),
            profile=BehaviorProfile(str(data["profile"])),
            root=root,
        )
        if root is not None:
            tree._next_node_id = _max_node_id(root) + 1
        return tree

    def save_json(self, path: str | Path) -> None:
        """Persist the serialized tree to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: str | Path) -> ID3DecisionTree:
        """Load an ID3DecisionTree from a JSON file."""
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def export_ascii(self) -> str:
        """Render the decision tree as an indented ASCII diagram."""
        header = (
            f"ID3DecisionTree(id={self._tree_id}, "
            f"profile={self._profile.value}, gen={self._generation})"
        )
        if self._root is None:
            return f"{header}\n  <unfitted>"

        lines = [header]
        self._format_ascii(self._root, prefix="", is_last=True, branch_label=None, out=lines)
        return "\n".join(lines)

    def _format_ascii(
        self,
        node: ID3Node,
        prefix: str,
        is_last: bool,
        branch_label: str | None,
        out: list[str],
    ) -> None:
        connector = "`-- " if is_last else "|-- "
        branch_prefix = f"[{branch_label}] -> " if branch_label is not None else ""
        if node.is_leaf:
            pred = (
                node.prediction.value
                if node.prediction is not None
                else node.majority_class.value
            )
            count = node.class_counts.get(pred, 0)
            desc = (
                f"LEAF {pred} ({count}/{node.samples}, "
                f"H={node.entropy:.3f}, id={node.node_id})"
            )
        else:
            attr_name = (
                node.split_attribute.value
                if node.split_attribute is not None
                else "UNKNOWN"
            )
            desc = (
                f"{attr_name}? (n={node.samples}, H={node.entropy:.3f}, "
                f"IG={node.info_gain:.3f}, fallback={node.majority_class.value}, "
                f"id={node.node_id})"
            )

        out.append(f"{prefix}{connector}{branch_prefix}{desc}")
        child_prefix = prefix + ("    " if is_last else "|   ")
        items = sorted(node.children.items())
        for idx, (branch, child) in enumerate(items):
            self._format_ascii(
                child,
                prefix=child_prefix,
                is_last=(idx == len(items) - 1),
                branch_label=branch,
                out=out,
            )

    def export_mermaid(self) -> str:
        """Render the decision tree as a Mermaid flowchart."""
        lines = ["flowchart TD"]
        if self._root is None:
            lines.append('    EMPTY["Unfitted Tree"]')
            return "\n".join(lines)

        self._format_mermaid(self._root, lines)
        return "\n".join(lines)

    def _format_mermaid(self, node: ID3Node, out: list[str]) -> None:
        nid = f"N{node.node_id}"
        if node.is_leaf:
            pred = (
                node.prediction.value
                if node.prediction is not None
                else node.majority_class.value
            )
            count = node.class_counts.get(pred, 0)
            out.append(f'    {nid}["{pred} ({count}/{node.samples})"]')
            return

        attr_name = (
            node.split_attribute.value if node.split_attribute is not None else "UNKNOWN"
        )
        out.append(
            f'    {nid}["{attr_name}? (n={node.samples}, IG={node.info_gain:.3f})"]'
        )
        for branch, child in sorted(node.children.items()):
            cid = f"N{child.node_id}"
            out.append(f'    {nid} -->|"{branch}"| {cid}')
            self._format_mermaid(child, out)

    def export_graph_payload(
        self,
        trace: ID3DecisionTrace | None = None,
        *,
        agent_id: str | None = None,
        turn: int | None = None,
    ) -> TreeVisualPayload:
        """Export normalized 2D tree topology and optional trace highlights."""
        return build_tree_visual_payload(
            self,
            trace=trace,
            agent_id=agent_id,
            turn=turn,
        )


def _collect_layout(
    node: ID3Node,
    leaves: list[ID3Node],
    nodes_by_id: dict[int, ID3Node],
) -> int:
    nodes_by_id[node.node_id] = node
    max_depth = node.depth
    if node.is_leaf or not node.children:
        leaves.append(node)
        return max_depth
    for _, child in sorted(node.children.items()):
        max_depth = max(max_depth, _collect_layout(child, leaves, nodes_by_id))
    return max_depth


def _shift_subtree_raw_x(
    node: ID3Node,
    delta: float,
    raw_x: dict[int, float],
) -> None:
    """Shift all nodes in a subtree rightward by `delta` iteratively."""
    if delta == 0.0:
        return
    stack: list[ID3Node] = [node]
    while stack:
        curr = stack.pop()
        raw_x[curr.node_id] += delta
        for child in curr.children.values():
            stack.append(child)


def _layout_subtree_contours(
    node: ID3Node,
    leaf_slots: Mapping[int, int],
    raw_x: dict[int, float],
) -> tuple[dict[int, float], dict[int, float]]:
    """Assign Reingold-Tilford contour-separated raw X positions post-order."""
    if node.is_leaf or not node.children:
        x_val = float(leaf_slots[node.node_id])
        raw_x[node.node_id] = x_val
        return {node.depth: x_val}, {node.depth: x_val}

    sorted_children = [child for _, child in sorted(node.children.items())]
    combined_left: dict[int, float] = {}
    combined_right: dict[int, float] = {}
    child_xs: list[float] = []

    for idx, child in enumerate(sorted_children):
        child_left, child_right = _layout_subtree_contours(child, leaf_slots, raw_x)
        if idx == 0:
            combined_left = dict(child_left)
            combined_right = dict(child_right)
            child_xs.append(raw_x[child.node_id])
            continue

        shift = 0.0
        for depth, left_x in child_left.items():
            if depth in combined_right:
                needed = (combined_right[depth] + 1.0) - left_x
                if needed > shift:
                    shift = needed

        if shift > 0.0:
            _shift_subtree_raw_x(child, shift, raw_x)
            child_left = {d: x + shift for d, x in child_left.items()}
            child_right = {d: x + shift for d, x in child_right.items()}

        for depth, x_val in child_left.items():
            if depth not in combined_left or x_val < combined_left[depth]:
                combined_left[depth] = x_val
        for depth, x_val in child_right.items():
            if depth not in combined_right or x_val > combined_right[depth]:
                combined_right[depth] = x_val

        child_xs.append(raw_x[child.node_id])

    parent_x = (child_xs[0] + child_xs[-1]) / 2.0
    raw_x[node.node_id] = parent_x
    combined_left[node.depth] = parent_x
    combined_right[node.depth] = parent_x
    return combined_left, combined_right


def _format_visual_node_label(node: ID3Node) -> str:
    if node.is_leaf:
        pred = (
            node.prediction
            if node.prediction is not None
            else node.majority_class
        )
        count = node.class_counts.get(pred.value, 0)
        return f"{pred.value} ({count}/{node.samples})"
    attr_name = (
        node.split_attribute.value if node.split_attribute is not None else "UNKNOWN"
    )
    return f"{attr_name} (n={node.samples})"


def build_tree_visual_payload(
    tree: ID3DecisionTree,
    trace: ID3DecisionTrace | None = None,
    *,
    agent_id: str | None = None,
    turn: int | None = None,
) -> TreeVisualPayload:
    """Build a serialized TreeVisualPayload with normalized 2D layout and trace highlights."""
    root = tree.root
    if root is None:
        raise RuntimeError(
            "ID3DecisionTree must be fitted before exporting graph payload"
        )

    leaves: list[ID3Node] = []
    nodes_by_id: dict[int, ID3Node] = {}
    max_depth = _collect_layout(root, leaves, nodes_by_id)

    num_leaves = len(leaves)
    leaf_slots = {leaf.node_id: idx for idx, leaf in enumerate(leaves)}
    raw_x: dict[int, float] = {}
    _layout_subtree_contours(root, leaf_slots, raw_x)

    x_coords: dict[int, float] = {}
    min_raw = min(raw_x.values())
    max_raw = max(raw_x.values())
    raw_span = max_raw - min_raw
    if num_leaves <= 1 or len(nodes_by_id) <= 1 or raw_span <= 1e-12:
        for nid in nodes_by_id:
            x_coords[nid] = 0.5
    else:
        for nid, rx in raw_x.items():
            x_coords[nid] = round(0.03 + 0.94 * ((rx - min_raw) / raw_span), 6)

    active_node_ids_list: list[int] = []
    active_node_id_set: set[int] = set()
    active_edge_keys_list: list[str] = []
    active_edge_key_set: set[str] = set()

    if trace is not None:
        terminal_node: ID3Node | None = root
        for step in trace.steps:
            src_node = nodes_by_id.get(step.node_id)
            if src_node is None:
                terminal_node = None
                break
            if src_node.node_id not in active_node_id_set:
                active_node_id_set.add(src_node.node_id)
                active_node_ids_list.append(src_node.node_id)
            if step.branch_taken == "FALLBACK":
                terminal_node = src_node
                break
            child = src_node.children.get(step.branch_taken)
            if child is None:
                terminal_node = None
                break
            edge_key = f"{src_node.node_id}->{child.node_id}"
            if edge_key not in active_edge_key_set:
                active_edge_key_set.add(edge_key)
                active_edge_keys_list.append(edge_key)
            terminal_node = child
        if terminal_node is not None and terminal_node.node_id not in active_node_id_set:
            active_node_id_set.add(terminal_node.node_id)
            active_node_ids_list.append(terminal_node.node_id)

    visual_nodes: list[TreeVisualNode] = []
    visual_edges: list[TreeVisualEdge] = []
    depth_denom = max(1, max_depth)

    # Explicit iterative preorder stack avoids nested closure cyclic GC references.
    stack: list[tuple[ID3Node, int | None, str]] = [(root, None, "")]
    while stack:
        node, parent_id, edge_label = stack.pop()
        y_val = round(0.1 + 0.8 * (node.depth / depth_denom), 6)
        visual_nodes.append(
            TreeVisualNode(
                node_id=node.node_id,
                is_leaf=node.is_leaf,
                depth=node.depth,
                samples=node.samples,
                entropy=node.entropy,
                info_gain=node.info_gain,
                split_attribute=(
                    node.split_attribute.value
                    if node.split_attribute is not None
                    else None
                ),
                majority_class=node.majority_class,
                prediction=node.prediction,
                class_counts=node.class_counts,
                label=_format_visual_node_label(node),
                parent_id=parent_id,
                edge_label=edge_label,
                x=x_coords[node.node_id],
                y=y_val,
                active=node.node_id in active_node_id_set,
            )
        )
        sorted_children = sorted(node.children.items())
        for branch, child in sorted_children:
            edge_key = f"{node.node_id}->{child.node_id}"
            visual_edges.append(
                TreeVisualEdge(
                    source_id=node.node_id,
                    target_id=child.node_id,
                    branch_label=branch,
                    edge_key=edge_key,
                    samples=child.samples,
                    active=edge_key in active_edge_key_set,
                )
            )
        for branch, child in reversed(sorted_children):
            stack.append((child, node.node_id, branch))

    return TreeVisualPayload(
        tree_id=tree.tree_id,
        generation=tree.generation,
        profile=tree.profile,
        nodes=tuple(visual_nodes),
        edges=tuple(visual_edges),
        active_node_ids=tuple(active_node_ids_list),
        active_edge_keys=tuple(active_edge_keys_list),
        root_id=root.node_id,
        predicted_class=trace.predicted_class if trace is not None else None,
        confidence=trace.confidence if trace is not None else 0.0,
        max_depth=max_depth,
        node_count=len(visual_nodes),
        agent_id=agent_id,
        turn=turn,
    )


def _max_node_id(node: ID3Node) -> int:
    max_id = node.node_id
    for child in node.children.values():
        max_id = max(max_id, _max_node_id(child))
    return max_id
