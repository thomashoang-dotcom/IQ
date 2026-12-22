"""Joint evaluation contracts: power recovery and honest membership scope."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from utility_compare.joint_evaluation import (joint_scores,certified_range_envelope,
    empirical_joint_membership,evaluate_joint_result,_preference_accuracy)


def catalog(X,seed=12):
    X=np.asarray(X,dtype=float)
    return SimpleNamespace(X_numeric=X,X=X,n=len(X),d=X.shape[1],seed=seed)


class JointEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.X=np.array([[1.,0.],[.7,.7],[0.,1.],[.1,.1]])
        self.catalog=catalog(self.X)
        self.truth={"weights":np.array([.65,.35]),"powers":np.array([.73,1.31]),"power_range":[.5,1.5]}
        self.actual=joint_scores(self.X,self.truth["weights"],self.truth["powers"])

    def result(self,selected=None,w=None,p=None):
        return {"selected":np.ones(len(self.X),dtype=bool) if selected is None else selected,
            "weights_estimate":self.truth["weights"] if w is None else w,
            "powers_estimate":self.truth["powers"] if p is None else p,
            "power_range":[.5,1.5],"membership_scope":"finite_ensemble_possible_not_certified",
            "membership_certified":False,"exact_membership":False}

    def test_exact_continuous_parameters_have_zero_separate_errors(self):
        metrics=evaluate_joint_result(self.result(),self.catalog,self.truth,.05)
        for name in ("weight_l1","weight_rmse","power_mae","power_rmse","power_max_error",
                     "power_log_rmse","heldout_utility_rmse","catalog_utility_rmse",
                     "marginal_curve_rmse","relative_marginal_curve_l2"):
            self.assertEqual(metrics[name],0.,name)
        self.assertTrue(metrics["power_estimate_available"])
        self.assertTrue(metrics["both_parameter_errors_improved"])
        self.assertFalse(metrics["membership_certified"])
        self.assertFalse(metrics["alpha_is_model_certificate"])
        self.assertEqual(metrics["marginal_curve_probe_count"],33)

    def test_uniform_midrange_prior_is_not_reported_as_recovered(self):
        metrics=evaluate_joint_result(self.result(w=np.array([.5,.5]),p=np.ones(2)),self.catalog,self.truth,.05)
        self.assertEqual(metrics["weights_changed_from_prior_l1"],0.)
        self.assertEqual(metrics["powers_changed_from_prior_rmse"],0.)
        self.assertAlmostEqual(metrics["weight_l1"],metrics["prior_weight_l1"])
        self.assertAlmostEqual(metrics["power_rmse"],metrics["prior_power_rmse"])
        self.assertFalse(metrics["weight_l1_improved"])
        self.assertFalse(metrics["power_rmse_improved"])
        self.assertFalse(metrics["joint_parameter_improved"])

    def test_known_membership_math_and_empty_output_do_not_fake_alpha(self):
        epsilon=.05;gold=1.05*self.actual>=self.actual.max()-1e-12
        exact=evaluate_joint_result(self.result(selected=gold),self.catalog,self.truth,epsilon)
        self.assertEqual(exact["formal_alpha"],0.)
        self.assertEqual(exact["precision"],1.);self.assertEqual(exact["recall"],1.)
        full=evaluate_joint_result(self.result(),self.catalog,self.truth,epsilon)
        expected=max(0.,float(np.max(self.actual.max()-1.05*self.actual[~gold])))
        self.assertAlmostEqual(full["formal_alpha"],expected)
        empty=evaluate_joint_result(self.result(selected=[]),self.catalog,self.truth,epsilon)
        self.assertIsNone(empty["formal_alpha"])
        self.assertFalse(empty["alpha_defined"])
        self.assertEqual(empty["bounded_spill"],0.)
        self.assertGreater(empty["false_negative"],0)

    def test_power_range_and_parameter_errors_are_not_silently_clipped(self):
        for field,bad in [("powers_estimate",np.array([.49,1.])),
                          ("powers_estimate",np.array([1.,1.51])),
                          ("weights_estimate",np.array([.4,.4])),
                          ("weights_estimate",np.array([1.1,-.1]))]:
            with self.subTest(field=field,bad=bad),self.assertRaises(ValueError):
                evaluate_joint_result({**self.result(),field:bad},self.catalog,self.truth,.05)
        with self.assertRaisesRegex(ValueError,"same user-elicited"):
            evaluate_joint_result({**self.result(),"power_range":[.4,1.5]},self.catalog,self.truth,.05)

    def test_finite_grid_baseline_has_no_invented_individual_power_errors(self):
        grid=np.array([.5,1.,1.5]);theta=np.array([[.2,.2,.2],[.1,.1,.2]])
        result={"selected":np.ones(len(self.X),dtype=bool),"grid_theta":theta.ravel(),
                "power_grid":grid,"diagnostic_weights":theta.sum(axis=1),"powers_estimate":None,
                "power_range":[.5,1.5],"membership_scope":"certified_pairwise_outer_offgrid",
                "membership_certified":True}
        metrics=evaluate_joint_result(result,self.catalog,self.truth,.05)
        self.assertFalse(metrics["power_estimate_available"])
        self.assertIsNone(metrics["power_rmse"]);self.assertIsNone(metrics["power_mae"])
        self.assertIsNone(metrics["joint_parameter_error"])
        self.assertEqual(metrics["weight_estimate_scope"],"baseline_grid_mass_diagnostic")
        self.assertIsNotNone(metrics["heldout_utility_rmse"])
        self.assertEqual(metrics["heldout_distribution"],"independent Uniform[0,1] probes, not the queried catalog")
        z=np.linspace(0.,1.,33)
        actual=self.truth["weights"][:,None]*z[None,:]**self.truth["powers"][:,None]
        estimated=np.stack([sum(theta[i,k]*z**grid[k] for k in range(len(grid))) for i in range(2)])
        error=estimated-actual
        self.assertAlmostEqual(metrics["marginal_curve_rmse"],float(np.sqrt(np.mean(error**2))))
        self.assertAlmostEqual(metrics["relative_marginal_curve_l2"],float(np.linalg.norm(error)/np.linalg.norm(actual)))

    def test_marginal_curves_preserve_zero_baseline_mass_without_inventing_shape(self):
        result={"selected":np.ones(len(self.X),dtype=bool),"grid_theta":np.array([1.,0.,0.,0.]),
                "power_grid":np.array([.5,1.5]),"powers_estimate":None,"power_range":[.5,1.5]}
        metrics=evaluate_joint_result(result,self.catalog,self.truth,.05)
        z=np.linspace(0.,1.,33)
        true_curves=self.truth["weights"][:,None]*z[None,:]**self.truth["powers"][:,None]
        estimated=np.stack([z**.5,np.zeros_like(z)])
        self.assertAlmostEqual(metrics["marginal_curve_rmse"],float(np.sqrt(np.mean((estimated-true_curves)**2))))
        self.assertIsNone(metrics["power_rmse"])
        self.assertIn("weighted attribute curves",metrics["marginal_curve_definition"])

    def test_continuous_marginal_errors_are_dimension_robust_in_relative_metric(self):
        result=self.result(w=np.array([.6,.4]),p=np.array([.77,1.26]))
        metrics=evaluate_joint_result(result,self.catalog,self.truth,.05)
        z=np.linspace(0.,1.,33)
        true_curves=self.truth["weights"][:,None]*z[None,:]**self.truth["powers"][:,None]
        estimated=result["weights_estimate"][:,None]*z[None,:]**result["powers_estimate"][:,None]
        self.assertAlmostEqual(metrics["relative_marginal_curve_l2"],float(np.linalg.norm(estimated-true_curves)/np.linalg.norm(true_curves)))
        self.assertTrue(np.isfinite(metrics["relative_marginal_curve_l2"]))

    def test_point_scores_must_match_the_reported_estimate(self):
        with self.assertRaisesRegex(ValueError,"point scores disagree"):
            evaluate_joint_result({**self.result(),"point_scores":np.zeros(len(self.X))},self.catalog,self.truth,.05)

    def test_estimated_ties_get_half_preference_credit(self):
        X=np.array([[1.,0.],[0.,1.]])
        truth={"weights":np.array([.8,.2]),"powers":np.ones(2),"power_range":[.5,1.5]}
        result={"selected":[0,1],"weights_estimate":np.array([.5,.5]),"powers_estimate":np.ones(2)}
        metrics=evaluate_joint_result(result,catalog(X),truth,.05)
        self.assertEqual(metrics["catalog_preference_accuracy"],.5)
        self.assertEqual(metrics["catalog_preference_accuracy_scope"],"exact_all_pairs")
        self.assertEqual(metrics["catalog_preference_accuracy_pairs"],1)
        self.assertEqual(metrics["heldout_preference_accuracy_scope"],"exact_all_pairs")
        self.assertEqual(metrics["heldout_preference_accuracy_pairs"],128*127//2)

    def test_exact_pair_accuracy_matches_brute_force_with_truth_and_estimate_ties(self):
        actual=np.array([.1,.1,.2,.4,.8]);predicted=np.array([.5,.6,.6,.5,.9])
        credits=[]
        for i in range(len(actual)):
            for j in range(i+1,len(actual)):
                if abs(actual[i]-actual[j])>1e-12:
                    credits.append(.5 if abs(predicted[i]-predicted[j])<=1e-12
                                   else float(np.sign(actual[i]-actual[j])==np.sign(predicted[i]-predicted[j])))
        value,details=_preference_accuracy(actual,predicted,return_details=True)
        self.assertEqual(value,np.mean(credits))
        self.assertTrue(details["exact"])
        self.assertEqual(details["pairs_evaluated"],10)
        self.assertEqual(details["informative_pairs"],9)
        self.assertIsNone(_preference_accuracy(np.ones(8),np.arange(8)))

    def test_large_catalog_pair_accuracy_is_bounded_deterministic_and_uniform(self):
        n=1000000;actual=np.arange(n,dtype=float)
        # The large path must not construct a full upper-triangle index array.
        with patch("utility_compare.joint_evaluation.np.triu_indices",side_effect=AssertionError("quadratic allocation")):
            value,details=_preference_accuracy(actual,-actual,max_pairs=4096,return_details=True)
            self.assertEqual(value,0.)
            self.assertFalse(details["exact"])
            self.assertEqual(details["pairs_evaluated"],4096)
            self.assertEqual(details["informative_pairs"],4096)
            self.assertEqual(details["total_pairs"],n*(n-1)//2)
            self.assertEqual(_preference_accuracy(actual,actual,max_pairs=4096),1.)
            self.assertEqual(_preference_accuracy(actual,np.ones(n),max_pairs=4096),.5)
        rng=np.random.default_rng(371);actual=rng.integers(0,11,size=600).astype(float)
        predicted=actual+rng.normal(0,5,size=600)
        exact=_preference_accuracy(actual,predicted,max_pairs=600*599//2)
        sampled,details=_preference_accuracy(actual,predicted,return_details=True)
        again,again_details=_preference_accuracy(actual,predicted,return_details=True)
        self.assertEqual(sampled,again);self.assertEqual(details,again_details)
        self.assertLess(abs(sampled-exact),.015)
        self.assertEqual(details["scope"],"uniform_distinct_endpoint_pairs_with_replacement")

    def test_evaluator_reports_sampled_catalog_pair_scope(self):
        X=np.linspace(0.,1.,1000)[:,None]
        truth={"weights":np.ones(1),"powers":np.array([.73]),"power_range":[.5,1.5]}
        result={"selected":np.ones(1000,dtype=bool),"weights_estimate":np.ones(1),
                "powers_estimate":np.array([1.31]),"power_range":[.5,1.5]}
        metrics=evaluate_joint_result(result,catalog(X),truth,.05)
        self.assertEqual(metrics["catalog_preference_accuracy"],1.)
        self.assertEqual(metrics["catalog_preference_accuracy_pairs"],65536)
        self.assertEqual(metrics["catalog_preference_accuracy_total_pairs"],1000*999//2)
        self.assertEqual(metrics["catalog_preference_accuracy_scope"],"uniform_distinct_endpoint_pairs_with_replacement")
        self.assertIsNotNone(metrics["catalog_preference_accuracy_seed"])

    def test_missing_result_stays_unavailable(self):
        metrics=evaluate_joint_result({"selected":None},self.catalog,self.truth,.05)
        self.assertFalse(metrics["evaluation_available"])
        self.assertIsNone(metrics["formal_alpha"])


class JointMembershipTests(unittest.TestCase):
    def learner(self,w=None,p=None):
        w=np.array([.6,.4]) if w is None else np.asarray(w)
        p=np.array([.71,1.29]) if p is None else np.asarray(p)
        return SimpleNamespace(weights=w,powers=p,power_range=[.5,1.5],
            particle_weights=np.array([[.3,.7],[.8,.2]]),
            particle_powers=np.array([[1.13,.83],[.91,1.17]]))

    def test_empirical_union_matches_direct_models_without_claiming_certificate(self):
        X=np.array([[1.,0.],[0.,1.],[.7,.7],[.1,.1]])
        learner=self.learner()
        result=empirical_joint_membership(X,learner,.05,batch_rows=1)
        direct=[]
        for w,p in [(learner.weights,learner.powers),*zip(learner.particle_weights,learner.particle_powers)]:
            scores=joint_scores(X,w,p)
            direct.append(1.05*scores>=scores.max()-1e-12)
        np.testing.assert_array_equal(result["selected"],np.any(direct,axis=0))
        self.assertFalse(result["membership_certified"])
        self.assertFalse(result["exact_membership"])
        self.assertEqual(result["membership_scope"],"finite_ensemble_possible_not_certified")
        self.assertTrue(result["envelope"]["membership_certified"])
        self.assertTrue(np.all(result["certified_envelope_selected"][result["selected"]]))

    def test_range_envelope_contains_targets_for_many_offgrid_utilities(self):
        rng=np.random.default_rng(42);X=rng.random((31,4));X=np.r_[X,np.full((1,4),.01)]
        result=certified_range_envelope(X,[.5,1.5],.05,batch_rows=7)
        self.assertFalse(result["selected"][-1])
        for _ in range(80):
            w=rng.dirichlet(np.ones(4));p=rng.uniform(.5,1.5,4)
            scores=joint_scores(X,w,p);gold=1.05*scores>=scores.max()-1e-12
            self.assertTrue(np.all(result["selected"][gold]))
        self.assertTrue(result["membership_certified"])
        self.assertFalse(result["uses_feedback"])

    def test_empirical_union_can_miss_truth_and_cannot_claim_valid_alpha(self):
        X=np.eye(2);learner=self.learner(w=[.99,.01],p=[.8,1.2])
        learner.particle_weights=np.array([[.9,.1],[.8,.2]])
        result=empirical_joint_membership(X,learner,.05)
        np.testing.assert_array_equal(result["selected"],[True,False])
        self.assertTrue(result["certified_envelope_selected"].all())
        evaluated={**result,"weights_estimate":learner.weights,"powers_estimate":learner.powers}
        truth={"weights":np.array([.01,.99]),"powers":np.array([.8,1.2]),"power_range":[.5,1.5]}
        metrics=evaluate_joint_result(evaluated,catalog(X),truth,.05)
        self.assertEqual(metrics["false_negative"],1)
        self.assertIsNone(metrics["formal_alpha"])
        self.assertFalse(metrics["coverage_valid"])
        self.assertFalse(metrics["membership_certified"])

    def test_uniform_or_zero_catalogs_keep_all_near_optimal_items(self):
        for X in (np.zeros((5,2)),np.full((5,2),.37)):
            empirical=empirical_joint_membership(X,self.learner(),0.)
            self.assertTrue(empirical["selected"].all())
            self.assertTrue(empirical["certified_envelope_selected"].all())

    def test_bad_values_and_out_of_range_particle_are_rejected(self):
        with self.assertRaises(ValueError):certified_range_envelope([[np.nan,0.]], [.5,1.5], .05)
        with self.assertRaises(ValueError):certified_range_envelope([[1.,0.]], [0.,1.5], .05)
        with self.assertRaises(ValueError):certified_range_envelope([[1.,0.]], [.5,1.5], -1.)
        learner=self.learner();learner.particle_powers[0,0]=2.
        with self.assertRaisesRegex(ValueError,"outside"):
            empirical_joint_membership([[1.,0.]],learner,.05)

    def test_full_5000_attribute_scoring_and_envelope_are_blocked(self):
        rng=np.random.default_rng(23);d=5000
        X=rng.random((7,d));w=rng.dirichlet(np.ones(d));p=rng.uniform(.5,1.5,d)
        np.testing.assert_allclose(joint_scores(X,w,p,batch_rows=2),np.power(X,p) @ w)
        out=certified_range_envelope(X,[.5,1.5],.05,batch_rows=2)
        self.assertEqual(out["selected"].shape,(7,))


if __name__=="__main__":unittest.main()
