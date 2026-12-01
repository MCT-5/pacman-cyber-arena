"""Information-theoretic metrics and continuous feature discretization for ID3."""

from __future__ import annotations

import bisect
import math
from collections import Counter
from collections.abc import Mapping, Sequence


def _validate_real_number(name: str, value: float | int) -> float:
    """Validate that value is a real, finite number (excluding bool and NaN)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def shannon_entropy(labels: Sequence[str]) -> float:
    """Compute exact Shannon entropy H(S) = -sum(p_i * log2(p_i)) in bits."""
    total = len(labels)
    if total == 0:
        return 0.0

    counts = Counter(labels)
    if len(counts) <= 1:
        return 0.0

    entropy = 0.0
    for count in counts.values():
        if count > 0:
            prob = count / total
            entropy -= prob * math.log2(prob)
    return 0.0 if entropy <= 0.0 else entropy


def information_gain(
    rows: Sequence[Mapping[str, str]],
    attr: str,
    labels: Sequence[str],
) -> float:
    """Compute exact information gain IG(S, A) = H(S) - sum_v (|S_v|/|S|) H(S_v)."""
    if len(rows) != len(labels):
        raise ValueError(
            f"rows length ({len(rows)}) must match labels length ({len(labels)})"
        )
    total = len(rows)
    if total == 0:
        return 0.0

    parent_entropy = shannon_entropy(labels)
    if parent_entropy == 0.0:
        return 0.0

    partitions: dict[str, list[str]] = {}
    for row, label in zip(rows, labels):
        if attr not in row:
            raise KeyError(f"Attribute {attr!r} missing from row")
        val = str(row[attr])
        partitions.setdefault(val, []).append(label)

    weighted_entropy = 0.0
    for sub_labels in partitions.values():
        weight = len(sub_labels) / total
        weighted_entropy += weight * shannon_entropy(sub_labels)

    gain = parent_entropy - weighted_entropy
    if gain < 0.0 and gain > -1e-12:
        return 0.0
    return max(0.0, gain)


def discretize_continuous(
    value: float,
    thresholds: Sequence[float],
    labels: Sequence[str],
) -> str:
    """Map a continuous scalar to a discrete label using sorted bin thresholds.

    With k thresholds [t_0, t_1, ..., t_{k-1}], expects k + 1 labels corresponding
    to half-open intervals (-inf, t_0), [t_0, t_1), ..., [t_{k-1}, +inf).
    """
    fval = _validate_real_number("value", value)
    if len(labels) != len(thresholds) + 1:
        raise ValueError(
            f"Expected {len(thresholds) + 1} labels for {len(thresholds)} thresholds, "
            f"got {len(labels)}"
        )

    parsed_thresholds: list[float] = []
    for idx, threshold in enumerate(thresholds):
        t = _validate_real_number(f"thresholds[{idx}]", threshold)
        if parsed_thresholds and t < parsed_thresholds[-1]:
            raise ValueError(
                f"thresholds must be sorted in non-decreasing order, got {thresholds!r}"
            )
        parsed_thresholds.append(t)

    bin_index = bisect.bisect_right(parsed_thresholds, fval)
    return str(labels[bin_index])


def discretize_series(
    values: Sequence[float],
    num_bins: int,
    labels: Sequence[str],
) -> list[str]:
    """Discretize a sequence of continuous numbers into equal-width bins."""
    if isinstance(num_bins, bool) or not isinstance(num_bins, int):
        raise TypeError(f"num_bins must be an integer, got {type(num_bins).__name__}")
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")
    if len(labels) != num_bins:
        raise ValueError(
            f"labels length ({len(labels)}) must equal num_bins ({num_bins})"
        )
    if not values:
        return []

    fvals = [_validate_real_number(f"values[{i}]", v) for i, v in enumerate(values)]
    if num_bins == 1:
        return [str(labels[0])] * len(fvals)

    min_val = min(fvals)
    max_val = max(fvals)
    span = max_val - min_val
    if span <= 0.0:
        return [str(labels[0])] * len(fvals)

    step = span / num_bins
    if step <= 0.0 or not math.isfinite(step):
        return [str(labels[0])] * len(fvals)

    thresholds = [min_val + (i * step) for i in range(1, num_bins)]
    return [discretize_continuous(v, thresholds, labels) for v in fvals]
