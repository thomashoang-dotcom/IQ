"""Independent exhaustive reference and adversarial continuous-family checks."""
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from utility_compare.joint_continuous_dual import (exponential_sum_lower_bounds,
    shared_power_dual_bound)
from utility_compare.joint_certified_membership import certified_joint_membership


def reference_fixture(seed=99152):
    rng = np.random.default_rng(seed)
    X = rng.random((12, 2))
    weights = rng.dirichlet(np.ones(2))
    powers = rng.uniform(.5, 1.5, 2)
    actual = (X**powers) @ weights
    history = []
    for a, b in [rng.choice(len(X), 2, False) for _ in range(12)]:
        history.append({"pair": [int(a), int(b)], "choice": 1 if actual[a] >= actual[b] else -1})
    return X, history, actual


def exhaustive_two_dimension_reference(X, history, epsilon, grid_points=121):
    """Enumerate every power pair on mesh, solve continuum of weights exactly.

    This is an independent finite-grid validation reference, not a continuous
    certificate. For every enumerated power vector the feasible simplex weight
    is an interval, so no weight grid can accidentally overlook a near tie.
    """
    powers = np.stack(np.meshgrid(np.linspace(.5, 1.5, grid_points),
                                 np.linspace(.5, 1.5, grid_points)), axis=-1).reshape(-1, 2)
    features = X[:, None, :] ** powers[None, :, :]
    lower, upper = np.zeros(len(powers)), np.ones(len(powers))

    def intersect(lo, hi, differences):
        slope = differences[:, 0] - differences[:, 1]
        intercept = differences[:, 1]
        positive, negative, constant = slope > 1e-14, slope < -1e-14, np.abs(slope) <= 1e-14
        lo[positive] = np.maximum(lo[positive], -intercept[positive] / slope[positive])
        hi[negative] = np.minimum(hi[negative], -intercept[negative] / slope[negative])
        lo[constant & (intercept < -1e-13)] = np.inf

    for entry in history:
        a, b = entry["pair"]
        difference = features[a] - features[b]
        if entry["choice"] == 0:
            intersect(lower, upper, difference)
            intersect(lower, upper, -difference)
        else:
            intersect(lower, upper, entry["choice"] * difference)
    possible = np.zeros(len(X), dtype=bool)
    for index in range(len(X)):
        lo, hi = lower.copy(), upper.copy()
        for competitor in range(len(X)):
            intersect(lo, hi, (1. + epsilon) * features[index] - features[competitor])
        possible[index] = bool(np.any(lo <= hi + 1e-12))
    return possible


class ContinuousSharedPowerTests(unittest.TestCase):
    def test_interval_taylor_bounds_cover_dense_scalar_minima_with_signed_terms(self):
        rng = np.random.default_rng(420001)
        values = rng.beta(.4, .6, size=(11, 9))
        values[0, :3], values[1, :3] = [0., 1., 0.], [1., 0., 0.]
        coefficients = rng.normal(size=11) * 7.
        lower = rng.uniform(.05, .8, 9)
        upper = lower + rng.uniform(.01, 2., 9)
        upper[-1] = lower[-1]
        bound, guard = exponential_sum_lower_bounds(values, coefficients, lower, upper, intervals=64)
        for index in range(9):
            grid = np.linspace(lower[index], upper[index], 25001)
            actual = np.sum(coefficients[:, None] * values[:, index, None] ** grid, axis=0)
            self.assertLessEqual(bound[index], float(actual.min()) + 1e-12)
        self.assertGreater(guard, 0.)

    def test_shared_power_coupling_improves_valid_exclusions_over_weight_envelope(self):
        X, history, actual = reference_fixture()
        kwargs = dict(point_scores=X.mean(1), anchor_count=2, max_lp_candidates=len(X), time_limit_seconds=5.)
        original = certified_joint_membership(X, (.5, 1.5), .05, history, coupled_candidates=0, **kwargs)
        strengthened = certified_joint_membership(X, (.5, 1.5), .05, history, coupled_candidates=len(X), **kwargs)
        self.assertEqual(int(original["selected"].sum()), 2)
        self.assertEqual(int(strengthened["selected"].sum()), 1)
        self.assertGreater(strengthened["shared_power_dual_excluded"], 0)
        gold = 1.05 * actual >= actual.max() - 1e-12
        self.assertTrue(np.all(strengthened["selected"][gold]))
        self.assertFalse(strengthened["shared_power_validation"]["search_mesh_is_model_restriction"])

    def test_exhaustive_power_pairs_and_exact_weight_intervals_are_never_removed(self):
        for seed in (99152, 99153, 99154, 99155):
            with self.subTest(seed=seed):
                X, history, _ = reference_fixture(seed)
                reference = exhaustive_two_dimension_reference(X, history, .05)
                certified = certified_joint_membership(X, (.5, 1.5), .05, history,
                    point_scores=X.mean(1), anchor_count=3, max_lp_candidates=len(X),
                    coupled_candidates=len(X), time_limit_seconds=5.)
                self.assertTrue(np.all(certified["selected"][reference]))

    def test_arbitrary_multipliers_reconstruct_lower_bound_for_all_feasible_samples(self):
        X, history, _ = reference_fixture()
        winners, losers = [], []
        for entry in history:
            a, b = entry["pair"]
            winner, loser = (a, b) if entry["choice"] == 1 else (b, a)
            winners.append(X[winner]); losers.append(X[loser])
        winners, losers = np.asarray(winners), np.asarray(losers)
        # Include a literal constraint w0>=0.1*w1. Validate only models that
        # satisfy it, without letting hidden weights/powers enter the bound.
        literal = sparse.csr_matrix([[-1., .1]])
        rhs = np.full(len(history) + 1, 1e-10)
        rng = np.random.default_rng(88203)
        y = -rng.random(len(rhs))
        lower = shared_power_dual_bound(X[9], X[10], 1.05, winners, losers,
            np.full(2, .5), np.full(2, 1.5), literal, rhs, y, intervals=64)
        self.assertIsNotNone(lower)
        w = rng.dirichlet(np.ones(2), size=10000)
        powers = rng.uniform(.5, 1.5, size=(len(w), 2))
        differences = np.sum(winners[None, :, :] ** powers[:, None, :] * w[:, None, :], axis=2)
        differences -= np.sum(losers[None, :, :] ** powers[:, None, :] * w[:, None, :], axis=2)
        feasible = np.all(differences >= 0., axis=1) & ((literal @ w.T).ravel() <= rhs[0])
        objective = np.sum((X[9] ** powers - 1.05 * X[10] ** powers) * w, axis=1)
        self.assertTrue(np.any(feasible))
        self.assertTrue(np.all(objective[feasible] >= lower[0] - lower[1]))

    def test_mesh_primal_objective_or_unvalidated_dual_cannot_remove_boundary(self):
        X = np.array([[1., 0.], [0., 1.], [.5, .5]])
        history = [{"pair": [0, 1], "choice": 0}]
        # At powers1,weights(.5,.5), all three are exact ties. A mesh LP with
        # an absurd primal value and no dual cannot certify their removal.
        with patch('utility_compare.joint_certified_membership.search_dual', return_value=None):
            result = certified_joint_membership(X, (.5, 1.5), 0., history,
                point_scores=np.array([3., 2., 1.]), time_limit_seconds=5.)
        self.assertTrue(np.all(result["selected"]))
        self.assertIsNone(shared_power_dual_bound(X[0], X[1], 1., X[[0]], X[[1]],
            np.full(2, .5), np.full(2, 1.5), sparse.csr_matrix((0, 2)), np.zeros(1), None))

    def test_deadline_and_dimension_guard_are_explicit_and_conservative(self):
        values = np.array([[.1, .9], [.8, .2]])
        self.assertIsNone(exponential_sum_lower_bounds(values, np.array([1., -1.]),
            np.full(2, .5), np.full(2, 1.5), deadline=time.perf_counter() - 1.))
        X, history, _ = reference_fixture()
        result = certified_joint_membership(X, (.5, 1.5), .05, history,
            coupled_search_dimension_limit=0, time_limit_seconds=5.)
        self.assertEqual(result["shared_power_search_lp_calls"], 0)
        self.assertFalse(result["shared_power_validation"]["search_enabled_for_dimension"])

    def test_thousand_attribute_stress_retains_unproved_candidates_and_flags_return_all(self):
        rng = np.random.default_rng(771000)
        X = rng.random((32, 1000))
        actual = (X ** rng.uniform(.5, 1.5, 1000)) @ rng.dirichlet(np.ones(1000))
        history = []
        for _ in range(14):
            a, b = rng.choice(len(X), 2, False)
            history.append({"pair": [int(a), int(b)], "choice": 1 if actual[a] >= actual[b] else -1})
        result = certified_joint_membership(X, (.5, 1.5), .05, history,
            point_scores=X.mean(1), max_lp_candidates=2, coupled_candidates=2,
            time_limit_seconds=2., anchor_count=2)
        gold = 1.05 * actual >= actual.max() - 1e-12
        self.assertTrue(np.all(result["selected"][gold]))
        self.assertTrue(result["returns_all"])
        self.assertEqual(result["selectivity_status"], "uninformative_full_catalog")
        self.assertEqual(result["shared_power_search_lp_calls"], 0)


if __name__ == '__main__':
    unittest.main()
