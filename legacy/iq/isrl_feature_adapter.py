"""Catalog-only linear feature maps for the AA and EA adapters.

The feature map is independent of the user's weights, powers and comparisons.
Every modeled feature uses power 1, including under nonlinear simulated beliefs.
"""

from __future__ import annotations

from hashlib import sha256

import numpy as np


_DEFAULT_WIDTHS = {"AA": 24, "EA": 8}
_MAX_WIDTHS = {"AA": 25, "EA": 10}
_POSITIVE_FLOOR = 1e-12
_SAMPLE_ROWS = 128


def _catalog_array(catalog):
    matrix = np.asarray(catalog)
    if (matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 2
            or matrix.dtype.kind not in "fiu"):
        raise ValueError("Expected a numeric catalog with at least two rows and columns.")
    return matrix


def _normalized(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        raise ValueError("ISRL catalog attributes must be finite benefit values in [0, 1].")
    return values


def _balanced_groups(matrix, width):
    """Recursively split columns into groups using observed row correlations."""
    rows = np.linspace(0, matrix.shape[0] - 1, min(_SAMPLE_ROWS, matrix.shape[0]), dtype=np.int64)
    sketch = _normalized(matrix[rows, :])
    centered = sketch - np.mean(sketch, axis=0)
    variation = np.linalg.norm(centered, axis=0)
    unit = np.divide(centered, variation, out=np.zeros_like(centered), where=variation > 0)

    def split(columns, groups_needed):
        if groups_needed == 1:
            return [np.sort(columns)]
        pivot = columns[np.argmax(variation[columns])]
        affinities = unit[:, pivot] @ unit[:, columns]
        ranked = columns[np.lexsort((columns, affinities))]
        left_groups = groups_needed // 2
        middle = len(ranked) * left_groups // groups_needed
        return split(ranked[:middle], left_groups) + split(ranked[middle:], groups_needed - left_groups)

    groups = split(np.arange(matrix.shape[1], dtype=np.int64), width)
    return groups, rows


def build_isrl_features(
    catalog, *, method, truth_family="linear", power_range=None, max_dimensions=None, block_rows=512,
):
    """Return a same-row power-1 matrix and a reproducible feature-map audit.

    Small catalogs retain each original feature. Larger catalogs use balanced,
    nonnegative grouped means. The optional range is accepted for integration
    compatibility and does not take part in feature construction.
    """
    if method not in _DEFAULT_WIDTHS:
        raise ValueError("The ISRL method must be AA or EA.")
    width_limit = _DEFAULT_WIDTHS[method] if max_dimensions is None else max_dimensions
    if (isinstance(width_limit, (bool, np.bool_)) or not isinstance(width_limit, (int, np.integer))
            or not 2 <= width_limit <= _MAX_WIDTHS[method]):
        raise ValueError(f"{method} feature width must be between 2 and {_MAX_WIDTHS[method]}.")
    if (isinstance(block_rows, (bool, np.bool_)) or not isinstance(block_rows, (int, np.integer))
            or block_rows < 1):
        raise ValueError("block_rows must be a positive integer.")

    matrix = _catalog_array(catalog)
    row_count, source_width = matrix.shape
    width = min(source_width, int(width_limit))
    if source_width == width:
        groups = [np.asarray([column], dtype=np.int64) for column in range(width)]
        sketch_rows = np.empty(0, dtype=np.int64)
        grouping = "identity_columns"
    else:
        groups, sketch_rows = _balanced_groups(matrix, width)
        grouping = "balanced_observed_column_correlation"

    projection = np.empty((row_count, width), dtype=np.float64)
    if source_width == width:
        for start in range(0, row_count, block_rows):
            stop = min(start + block_rows, row_count)
            np.maximum(_normalized(matrix[start:stop, :]), _POSITIVE_FLOOR, out=projection[start:stop, :])
    else:
        grouped_columns = np.concatenate(groups)
        group_sizes = np.asarray([len(group) for group in groups], dtype=np.int64)
        offsets = np.cumsum(group_sizes) - group_sizes
        for start in range(0, row_count, block_rows):
            stop = min(start + block_rows, row_count)
            values = _normalized(matrix[start:stop, grouped_columns])
            means = np.add.reduceat(values, offsets, axis=1) / group_sizes
            np.clip(means, _POSITIVE_FLOOR, 1.0, out=projection[start:stop, :])

    digest = sha256(memoryview(projection).cast("B")).hexdigest()
    variability = np.std(projection, axis=0)
    nonlinear = truth_family in {"nonlinear", "continuous_power", "nonlinear_continuous"}
    audit = {
        "adapter_revision": "power1-grouped-means-v1",
        "method": method,
        "truth_family": truth_family,
        "modeled_power": 1.0,
        "modeled_power_is_fixed": True,
        "power_range_consumed": False,
        "model_mismatch": nonlinear,
        "input_rows": row_count,
        "input_dimensions": source_width,
        "feature_dimensions": width,
        "requested_feature_limit": int(width_limit),
        "grouping": grouping,
        "feature_to_columns": [group.tolist() for group in groups],
        "group_sizes": [len(group) for group in groups],
        "grouping_sample_row_ids": sketch_rows.tolist(),
        "row_map": "identity (original zero-based row IDs)",
        "positive_floor": _POSITIVE_FLOOR,
        "feature_stddev": variability.tolist(),
        "feature_min": np.min(projection, axis=0).tolist(),
        "feature_max": np.max(projection, axis=0).tolist(),
        "feature_matrix_sha256": digest,
        "fit_inputs": "normalized benefit catalog only",
    }
    return projection, audit


def select_isrl_candidates(features, max_candidates=192):
    """Bound interaction geometry without changing the ranking universe.

    The pool uses high-scoring points for public simplex probes, then adds
    deterministic farthest-point coverage in the observed feature space.
    Returned IDs always index the original row order.
    """
    matrix = _normalized(_catalog_array(features))
    if (isinstance(max_candidates, (bool, np.bool_))
            or not isinstance(max_candidates, (int, np.integer)) or max_candidates < 2):
        raise ValueError("The interaction candidate limit must be an integer of at least two.")

    n, d = matrix.shape
    if n <= max_candidates:
        ids = np.arange(n, dtype=np.int64)
        rule = "all catalog rows"
        support_count = n
        coverage_count = 0
    else:
        coverage_cap = min(16, max(1, max_candidates // 4))
        support_cap = max_candidates - coverage_cap
        rng = np.random.default_rng(np.random.SeedSequence([n, d, 87310]))
        directions = np.vstack((
            np.full((1, d), 1 / d), np.eye(d),
            rng.dirichlet(np.full(d, .3), size=48), rng.dirichlet(np.ones(d), size=48),
        ))[:support_cap]
        support = np.unique(np.argmax(matrix @ directions.T, axis=0))
        support_count = int(support.size)
        span = np.ptp(matrix, axis=0)
        scaled = np.divide(matrix, span, out=np.zeros_like(matrix), where=span > 0)
        distances = np.full(n, np.inf)

        def add_point(index):
            delta = scaled - scaled[index]
            np.minimum(distances, np.einsum("ij,ij->i", delta, delta), out=distances)

        for index in support:
            add_point(index)
        added = []
        for _ in range(coverage_cap):
            index = int(np.argmax(distances))
            if distances[index] <= 1e-24:
                break
            added.append(index)
            add_point(index)

        ids = np.sort(np.concatenate((support, np.asarray(added, dtype=np.int64))))
        coverage_count = len(added)
        rule = "public simplex support probes plus farthest-point projected-space coverage"

    audit = {
        "candidate_ids": ids.tolist(), "candidate_count": int(ids.size),
        "candidate_limit": int(max_candidates), "rule": rule, "full_catalog_rows": n,
        "support_count": support_count, "coverage_count": coverage_count,
        "all_rows_eligible_for_evaluation": True,
        "selection_inputs": "observable model features only",
    }
    return ids, audit
