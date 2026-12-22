"""Independent continuous-extrema and coverage checks, not ensemble agreement."""
import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from utility_compare.joint_certified_membership import (continuous_power_difference_bounds,
    certified_joint_membership, _dual_lower_bound)
from utility_compare.joint_evaluation import certified_range_envelope
from utility_compare.joint_language import parse_user_preferences


class ContinuousExtremaTests(unittest.TestCase):
    def test_analytic_bounds_cover_dense_grid_and_interior_stationary_points(self):
        rng = np.random.default_rng(98177)
        a = np.r_[rng.random(80), 0., 1., 0., 1., .4, .999999999999, .99999999999]
        b = np.r_[rng.random(80), 0., 0., 1., 1., .4, .99999999999, .999999999999]
        for coefficient in (.3, 1., 1.05, 2.7):
            lower, upper = continuous_power_difference_bounds(a, b, coefficient, (.5, 1.5))
            grid = np.linspace(.5, 1.5, 20001)
            brute = a[:, None] ** grid - coefficient * b[:, None] ** grid
            self.assertTrue(np.all(lower <= brute.min(axis=1) + 1e-13))
            self.assertTrue(np.all(upper >= brute.max(axis=1) - 1e-13))
            np.testing.assert_allclose(lower, brute.min(axis=1), atol=2e-8, rtol=0)
            np.testing.assert_allclose(upper, brute.max(axis=1), atol=2e-8, rtol=0)
        # Scalar callers must have the same stationary-point behavior.
        lo, hi = continuous_power_difference_bounds(.1, .6, 1., (.5, 1.5))
        self.assertLess(lo, min(.1 ** .5 - .6 ** .5, .1 ** 1.5 - .6 ** 1.5))
        self.assertGreater(hi, lo)

    def test_per_attribute_intervals_and_fixed_boundaries(self):
        a = np.array([[0., .2, .9], [1., .4, .7]])
        b = np.array([1., .8, .1])
        ranges = (np.array([.2, .7, 1.]), np.array([1., 1.4, 1.]))
        low, high = continuous_power_difference_bounds(a, b, 1.2, ranges)
        for i in range(2):
            for j in range(3):
                grid = np.linspace(ranges[0][j], ranges[1][j], 5001)
                value = a[i, j] ** grid - 1.2 * b[j] ** grid
                self.assertLessEqual(low[i, j], value.min() + 1e-13)
                self.assertGreaterEqual(high[i, j], value.max() - 1e-13)

    def test_invalid_extrema_inputs_are_rejected(self):
        for a, b, c, interval in ((-.1,.4,1.,(.5,1.5)),(.1,1.1,1.,(.5,1.5)),
                (.1,.4,0.,(.5,1.5)),(.1,.4,np.inf,(.5,1.5)),(.1,.4,1.,(0.,1.5))):
            with self.subTest(a=a,b=b,c=c,interval=interval), self.assertRaises(ValueError):
                continuous_power_difference_bounds(a,b,c,interval)


class CertifiedJointMembershipTests(unittest.TestCase):
    def test_dominated_low_tuple_is_actually_excluded_without_returning_all(self):
        X = np.array([[.95,.95], [.01,.01], [.8,.7], [0.,0.], [1.,1.]])
        result = certified_joint_membership(X, (.5,1.5), .05, [], time_limit_seconds=5.)
        self.assertFalse(result["selected"][1])
        self.assertFalse(result["selected"][3])
        self.assertTrue(result["selected"][4])
        self.assertFalse(result["returns_all"])
        self.assertTrue(result["membership_certified"])
        self.assertFalse(result["exact_membership"])
        self.assertGreater(result["certified_excluded"], 0)

    def test_observed_feedback_tightens_beyond_blind_range_and_simplex(self):
        # User truth w=(.9,.1), m=(1,1) prefers (.25,0) over (0,1).
        # The necessary constraint is .5*w0 >= w1. It proves item1 is bad,
        # although that item remains possible without the observed answer.
        X = np.array([[.9,.1], [.1,.9], [.25,0.], [0.,1.]])
        scores = np.array([1., .2, .1, .3])
        empty = certified_joint_membership(X, (.5,1.5), .05, [], point_scores=scores,
            anchor_count=1, time_limit_seconds=5.)
        learned = certified_joint_membership(X, (.5,1.5), .05, [{"pair":[2,3],"choice":1}],
            point_scores=scores, anchor_count=1, max_lp_candidates=10, time_limit_seconds=5.)
        self.assertTrue(empty["selected"][1])
        self.assertFalse(learned["selected"][1])
        self.assertEqual(learned["statuses"][1], "excluded_feedback_dual_certificate")
        self.assertGreater(learned["feedback_dual_excluded"], 0)
        self.assertTrue(learned["uses_feedback"])

    def test_gold_coverage_for_many_fresh_continuous_users_and_truthful_comparisons(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(109801 + seed)
                d = (3,7,12)[seed % 3]
                X = rng.beta(.6 + seed%3, 1.4, size=(24,d))
                X[0], X[1] = 0., 1.
                w = rng.dirichlet(np.full(d,.8))
                if seed % 4 == 0:
                    w[0] = 0.; w /= w.sum()
                powers = rng.uniform(.5,1.5,d)
                actual = (X**powers) @ w
                history = []
                for _ in range(10):
                    a,b = rng.choice(len(X),2,replace=False)
                    gap = actual[a] - actual[b]
                    history.append({"pair":[int(a),int(b)], "choice":1 if gap>0 else -1 if gap<0 else 0})
                empirical = rng.random(len(X)) > .5
                result = certified_joint_membership(X,(.5,1.5),.05,history,empirical_selected=empirical,
                    point_scores=rng.random(len(X)),max_lp_candidates=12,time_limit_seconds=5.,anchor_count=3)
                gold = 1.05*actual >= actual.max()-1e-12
                self.assertTrue(np.all(result["selected"][gold]))
                self.assertIsNone(result["certificate_fallback_reason"])

    def test_infeasible_feedback_falls_back_to_safe_range_envelope(self):
        X = np.array([[.1,.1],[.9,.9],[.4,.6]])
        result = certified_joint_membership(X,(.5,1.5),.05,[{"pair":[0,1],"choice":1}],time_limit_seconds=5.)
        expected = certified_range_envelope(X,(.5,1.5),.05)
        np.testing.assert_array_equal(result["selected"],expected["selected"])
        self.assertEqual(result["certificate_fallback_reason"],"feedback_weight_region_infeasible")
        self.assertFalse(result["uses_feedback"])
        self.assertEqual(result["certificate_method"],"range_envelope_fallback")

    def test_zero_deadline_retains_range_envelope_and_consumes_no_solver_calls(self):
        X=np.array([[.1,.9],[.9,.1]])
        with patch('utility_compare.joint_certified_membership.linprog') as solve:
            result=certified_joint_membership(X,(.5,1.5),.05,[{"pair":[0,1],"choice":-1}],time_limit_seconds=0.)
            solve.assert_not_called()
        self.assertTrue(result["time_exhausted"])
        self.assertEqual(result["lp_calls"],0)
        np.testing.assert_array_equal(result["selected"],certified_range_envelope(X,(.5,1.5),.05)["selected"])

    def test_optimistic_primal_fun_is_not_an_exclusion_certificate(self):
        X=np.array([[.9,.1],[.1,.9],[.25,0.],[0.,1.]])
        from utility_compare.joint_certified_membership import linprog as real_solve
        fake=SimpleNamespace(success=True,fun=99999.,ineqlin=SimpleNamespace(marginals=np.array([0.])))
        calls=[]
        def solve(*args,**kwargs):
            calls.append(1)
            return real_solve(*args,**kwargs) if len(calls)==1 else fake
        with patch('utility_compare.joint_certified_membership.linprog',side_effect=solve):
            result=certified_joint_membership(X,(.5,1.5),.05,[{"pair":[2,3],"choice":1}],
                point_scores=np.array([1.,.2,.1,.3]),anchor_count=1,time_limit_seconds=5.)
        self.assertTrue(result["selected"][1])

    def test_timeout_or_solver_error_does_not_exclude_an_unresolved_candidate(self):
        X=np.array([[.9,.1],[.1,.9],[.25,0.],[0.,1.]])
        from utility_compare.joint_certified_membership import linprog as real_solve
        for response in (RuntimeError("solver failed"),SimpleNamespace(success=False,status=1,ineqlin=None)):
            calls=[]
            def solve(*args,**kwargs):
                calls.append(1)
                if len(calls)==1:return real_solve(*args,**kwargs)
                if isinstance(response,Exception):raise response
                return response
            with self.subTest(response=type(response).__name__),patch('utility_compare.joint_certified_membership.linprog',side_effect=solve):
                result=certified_joint_membership(X,(.5,1.5),.05,[{"pair":[2,3],"choice":1}],
                    point_scores=np.array([1.,.2,.1,.3]),anchor_count=1,time_limit_seconds=5.)
            self.assertTrue(result["selected"][1])
            self.assertGreater(result["unresolved_count"],0)

    def test_ties_create_two_necessary_directions_and_preserve_truth(self):
        X=np.array([[1.,0.],[0.,1.],[.7,.7]])
        result=certified_joint_membership(X,(.5,1.5),.05,[{"pair":[0,1],"choice":0}],time_limit_seconds=5.)
        self.assertEqual(result["feedback_constraint_rows"],2)
        actual=X@np.array([.5,.5]);gold=1.05*actual>=actual.max()
        self.assertTrue(np.all(result["selected"][gold]))

    def test_revalidated_literal_text_can_tighten_but_fabricated_proposals_cannot(self):
        names=["quality","cost"]
        X=np.array([[.9,.1],[.1,.9],[.25,0.],[0.,1.]])
        text="quality is more important than cost. cost is between 0.0 and 0.2 times as important as quality."
        parsed=parse_user_preferences(text,names,backend="template")
        result=certified_joint_membership(X,(.5,1.5),.05,[],parsed_preferences=parsed,attribute_names=names,
            point_scores=np.array([1.,.2,.1,.3]),anchor_count=1,time_limit_seconds=5.)
        self.assertGreater(result["literal_evidence_counts"]["mass_orders"],0)
        # Reparse original text; manually supplied constraints never become facts.
        fabricated={"input":"Maybe quality is more important than cost.","schema":names,
            "constraints":[{"kind":"attribute_mass_ratio_interval","numerator":"cost","reference":"quality","lower":0.,"upper":.01}]}
        ignored=certified_joint_membership(X,(.5,1.5),.05,[],parsed_preferences=fabricated,attribute_names=names,
            point_scores=np.array([1.,.2,.1,.3]),anchor_count=1,time_limit_seconds=5.)
        self.assertEqual(sum(ignored["literal_evidence_counts"].values()),0)
        self.assertTrue(ignored["selected"][1])

    def test_literal_ratios_and_curvature_preserve_truth_and_can_exclude(self):
        names=["quality","cost"]
        X=np.array([[.9,.1],[.1,.9],[.25,0.],[0.,1.],[.6,.6]])
        text=("quality is more important than cost. cost has between 0.0 and 0.2 times the importance of quality. "
              "quality has diminishing returns across its normalized scale. "
              "cost has accelerating returns across its normalized scale.")
        parsed=parse_user_preferences(text,names,backend="template")
        actual=(X**np.array([.8,1.2]))@np.array([.9,.1])
        result=certified_joint_membership(X,(.5,1.5),.05,[],parsed_preferences=parsed,attribute_names=names,
            point_scores=actual,anchor_count=1,time_limit_seconds=5.)
        self.assertEqual(result["literal_evidence_counts"],{"mass_orders":1,"mass_ratios":1,"curvature":2})
        self.assertTrue(np.all(result["selected"][1.05*actual>=actual.max()]))
        self.assertFalse(result["selected"][1])
        conflict=parse_user_preferences("quality has diminishing returns across its normalized scale.",names)
        fallback=certified_joint_membership(X,(1.1,1.5),.05,[],parsed_preferences=conflict,attribute_names=names)
        self.assertEqual(fallback["certificate_fallback_reason"],"literal_curvature_conflicts_with_range")
        self.assertFalse(fallback["uses_feedback"])
        np.testing.assert_array_equal(fallback["selected"],certified_range_envelope(X,(1.1,1.5),.05)["selected"])

    def test_malformed_feedback_and_diagnostics_cannot_be_hidden_truth_inputs(self):
        X=np.array([[.1,.9],[.9,.1]])
        for history in ([{"pair":[0,1],"choice":True}],[{"pair":[0,2],"choice":1}],[{"pair":[0,0],"choice":0}],{}):
            with self.subTest(history=history),self.assertRaises(ValueError):
                certified_joint_membership(X,(.5,1.5),.05,history)
        self.assertNotIn("truth",inspect.signature(certified_joint_membership).parameters)
        self.assertNotIn("powers",inspect.signature(certified_joint_membership).parameters)


if __name__ == '__main__':unittest.main()
