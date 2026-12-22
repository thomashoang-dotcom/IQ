"""Sparse LP and bounded feature storage used only by the IOD baseline.

These numerical helper bodies are preserved from the verified earlier sparse
LP adapter. They contain no preference point learner, synthetic truth generator
or fixed candidate dictionary. The observed user range supplies each grid.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Sequence
import time
import warnings

import numpy as np
from scipy import sparse
from scipy.optimize import linprog as _scipy_linprog, OptimizeWarning


def linprog(*args, **kwargs):
    # HiGHS has process-global threading state. Match original IOD's threads=1
    # before the first solve so the two systems can run in either order.
    kwargs['options']={**kwargs.get('options',{}),'threads':1}
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
        return _scipy_linprog(*args,**kwargs)


def power_features(X: np.ndarray, powers: Sequence[float]) -> np.ndarray:
    """IOD paper basis: attribute-major, then increasing dictionary index."""
    values = np.asarray(X, dtype=np.float64)
    dictionary = np.asarray(powers, dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("X must be a nonempty finite two-dimensional array")
    if np.any(values < 0) or np.any(values > 1):
        raise ValueError("X must already be normalized to [0, 1]")
    if (dictionary.ndim != 1 or len(dictionary) == 0
            or not np.isfinite(dictionary).all() or np.any(dictionary <= 0)
            or len(np.unique(dictionary)) != len(dictionary)):
        raise ValueError("powers must contain distinct finite positive atoms")
    return np.ascontiguousarray(
        (values[:, :, None] ** dictionary[None, None, :]).reshape(len(values), -1)
    )


class ScaleDeadline(RuntimeError):
    """The configured interaction/LP time budget has been consumed."""


class SparseCoefficientPolytope:
    """The original simplex-and-linear-cuts region, stored as CSR rows.

    No sparsity of the hidden coefficients is assumed. Only storage of observed
    constraint coefficients is sparse. Native initialization may still create
    one dense temporary row at a time.
    """

    def __init__(self, d, L, A_ub=None, b_ub=None, *, deadline=None):
        self.d, self.L = int(d), int(L)
        if self.d < 1 or self.L < 1:
            raise ValueError("d and L must be positive")
        self.K = self.d * self.L
        self.A_ub, self.b_ub = [], []
        self.deadline = deadline
        self._matrix = None
        self.last_solution = None
        self.recent_solutions = deque(maxlen=16)
        self.lp_calls, self.lp_seconds = 0, 0.
        if A_ub is not None:
            rows = [A_ub.getrow(i) for i in range(A_ub.shape[0])] if sparse.issparse(A_ub) else A_ub
            bounds = [] if b_ub is None else b_ub
            if len(rows) != len(bounds):
                raise ValueError("Constraint rows and bounds differ in length")
            for row, bound in zip(rows, bounds):
                self.add_le(row, bound)

    def arrays(self):
        if self._matrix is None:
            self._matrix = (sparse.vstack(self.A_ub, format="csr") if self.A_ub
                            else sparse.csr_matrix((0, self.K), dtype=np.float64))
        return self._matrix, np.asarray(self.b_ub, dtype=np.float64)

    def add_le(self, row, bound):
        if sparse.issparse(row):
            values = sparse.csr_matrix(row, dtype=np.float64)
            if values.shape == (self.K, 1):
                values = values.T.tocsr()
        else:
            values = np.asarray(row, dtype=np.float64)
            if values.shape != (self.K,):
                raise ValueError("polytope constraint has the wrong width")
            values = sparse.csr_matrix(values.reshape(1, -1))
        if values.shape != (1, self.K) or not np.isfinite(values.data).all() or not np.isfinite(bound):
            raise ValueError("Constraint must be a finite row of the expected width")
        self.A_ub.append(values.copy()); self.b_ub.append(float(bound)); self._matrix = None

    def clone(self):
        result = type(self)(self.d, self.L, self.A_ub, self.b_ub, deadline=self.deadline)
        result.last_solution = None if self.last_solution is None else self.last_solution.copy()
        result.recent_solutions = deque((x.copy() for x in self.recent_solutions), maxlen=16)
        result.lp_calls, result.lp_seconds = self.lp_calls, self.lp_seconds
        return result

    def contains(self, theta, tolerance=1e-7):
        x = np.asarray(theta, dtype=np.float64)
        A, b = self.arrays()
        return bool(x.shape == (self.K,) and np.isfinite(x).all()
                    and x.min() >= -tolerance and abs(float(x.sum()) - 1.) <= tolerance
                    and (not len(b) or float(np.max(A @ x - b)) <= tolerance))

    def _remaining(self):
        remaining = np.inf if self.deadline is None else self.deadline - time.perf_counter()
        if remaining <= 0:
            raise ScaleDeadline("IOD interaction time budget exhausted")
        return remaining

    def solve(self, objective, *, maximize=False):
        c = np.asarray(objective, dtype=np.float64)
        if c.shape != (self.K,) or not np.isfinite(c).all():
            raise ValueError("LP objective must be a finite full-dimensional vector")
        c = -c if maximize else c
        A, b = self.arrays()
        result = None
        for attempt, method in enumerate(("highs", "highs-ds", "highs-ipm")):
            remaining = self._remaining()
            solve_A, solve_b = A, b
            if attempt and len(b):
                scales = np.maximum(np.asarray(abs(A).max(axis=1).toarray()).ravel(), abs(b))
                scales = np.where(scales > 1e-12, scales, 1.)
                solve_A, solve_b = sparse.diags(1. / scales) @ A, b / scales
            options = {"presolve": attempt == 0, "primal_feasibility_tolerance": 1e-9 if not attempt else 1e-8,
                       "dual_feasibility_tolerance": 1e-9 if not attempt else 1e-8,
                       "ipm_optimality_tolerance": 1e-9 if not attempt else 1e-8}
            if np.isfinite(remaining):
                options["time_limit"] = max(1e-4, remaining)
            started = time.perf_counter()
            result = linprog(c, A_ub=solve_A if len(b) else None, b_ub=solve_b if len(b) else None,
                             A_eq=sparse.csr_matrix(np.ones((1, self.K))), b_eq=[1.],
                             bounds=(0., None), method=method, options=options)
            self.lp_calls += 1; self.lp_seconds += time.perf_counter() - started
            if result.success and result.x is not None and np.isfinite(result.fun):
                x = np.asarray(result.x, dtype=np.float64)
                if self.contains(x, tolerance=1e-7):
                    self.last_solution = x.copy(); self.recent_solutions.append(x.copy())
                    value = -float(result.fun) if maximize else float(result.fun)
                    return value, x
            if result.status == 1:
                raise ScaleDeadline("IOD LP reached its configured interaction deadline")
            if result.status != 4 and not result.success:
                break
        raise RuntimeError("Sparse IOD LP failed: " + str(getattr(result, "message", "unknown solver failure")))

    def feasible_point(self):
        return self.solve(np.zeros(self.K))[1]


def _build_numeric_features(X, powers, path, batch_rows=64):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64,
                                      shape=(len(X), X.shape[1] * len(powers)))
    for start in range(0, len(X), batch_rows):
        stop = min(start + batch_rows, len(X))
        matrix[start:stop] = power_features(X[start:stop], powers)
    matrix.flush()
    return matrix
