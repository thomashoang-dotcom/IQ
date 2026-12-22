"""Continuous-parameter tests; no fixed exponent candidates or hidden oracle."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import check_grad
from scipy.special import expit

from utility_compare.joint_learner import JointUtilityLearner


class JointLearnerTests(unittest.TestCase):
    def learner(self,d=2,**kwargs):
        options=dict(seed=13,ensemble_size=2,fit_steps=100,ensemble_steps=5)
        options.update(kwargs)
        return JointUtilityLearner(d,(.4,2.7),**options)

    def test_range_must_be_observed_and_powers_are_continuous(self):
        with self.assertRaises(TypeError):JointUtilityLearner(2)
        for interval in ((0.,1.),(-1.,2.),(2.,1.),(.5,np.inf),(1.,1.)):
            with self.subTest(interval=interval),self.assertRaises(ValueError):
                JointUtilityLearner(2,interval)
        learned=self.learner()
        self.assertTrue(np.all(learned.particle_powers>.4))
        self.assertTrue(np.all(learned.particle_powers<2.7))
        self.assertFalse(np.isin(learned.particle_powers,[.5,1.,2.]).any())
        known=JointUtilityLearner(2,(1.17,1.17),allow_known_power=True,ensemble_size=1)
        np.testing.assert_array_equal(known.powers,[1.17,1.17])
        self.assertTrue(known.known_power_ablation)

    def test_exact_analytic_gradient_for_both_parameter_sets(self):
        learned=self.learner(regularization=.03)
        learned.observe_many([[.7,.1],[0.,.8]],[[.2,.8],[.4,1.]], [1,-1],fit=False)
        learned.add_mass_order(0,1)
        learned.add_mass_ratio(1,0,.1,.8)
        learned.add_curvature_evidence(0,"diminishing")
        point=np.array([.3,-.3,-.2,.4])
        error=check_grad(lambda p:learned._objective(p)[0],lambda p:learned._objective(p)[1],point)
        self.assertLess(error,2e-6)
        objective,gradient=learned._objective(point)
        self.assertTrue(np.isfinite(objective))
        self.assertGreater(np.linalg.norm(gradient[:2]),0.)
        self.assertGreater(np.linalg.norm(gradient[2:]),0.)

    def test_correct_sign_comparison_still_updates_weights_and_powers(self):
        learned=self.learner()
        old_weights,old_powers=learned.weights.copy(),learned.powers.copy()
        # A near-boundary contrast can be informative even when the point's
        # current sign is right. A large, unanimous dominance margin need not
        # induce an artificial curvature update in a noiseless-sign model.
        a=np.array([.1,.8]);first_b=.4
        exponent=learned.powers[0]
        second_b=(np.sum(a**exponent)-first_b**exponent-2e-4)**(1/exponent)
        b=np.array([first_b,second_b])
        self.assertGreater(learned.predict([a])[0],learned.predict([b])[0])
        learned.observe(a,b,1)
        self.assertGreater(np.linalg.norm(learned.weights-old_weights),1e-5)
        self.assertGreater(np.linalg.norm(learned.powers-old_powers),1e-5)
        self.assertEqual(learned.observation_count,1)
        self.assertFalse(learned.last_fit["finite_power_dictionary"])
        self.assertLessEqual(learned.last_fit["point"]["objective"],learned.last_fit["point"]["initial_objective"])
        diagnostic=learned.last_fit['learning_diagnostics']
        self.assertEqual(diagnostic['full_raw_attribute_dimensions'],2)
        self.assertEqual(diagnostic['newest_observation']['choice'],1)
        self.assertGreater(diagnostic['weight_l1_change'],0.)
        self.assertGreater(diagnostic['power_rmse_change'],0.)
        self.assertLessEqual(diagnostic['feedback_log_loss_after'],diagnostic['feedback_log_loss_before'])
        self.assertEqual(learned.last_fit['observations_added_since_previous_fit'],1)

    def test_finite_nonconverged_fit_is_explicit_and_does_not_claim_recovery(self):
        learned=self.learner()
        def stopped(fun,start,**kwargs):
            value,gradient=fun(start)
            return SimpleNamespace(x=start.copy(),fun=value,jac=gradient,success=False,status=1,nit=1,
                                   message='iteration limit reached')
        with patch('utility_compare.joint_learner.minimize',side_effect=stopped):
            learned.observe([.2,.8],[.7,.3],1)
        self.assertTrue(learned.last_fit['finite_progress_validated'])
        self.assertFalse(learned.last_fit['point_optimizer_converged'])
        self.assertEqual(learned.last_fit['fit_status'],'finite_nonconverged_fit')
        self.assertEqual(learned.last_fit['point']['termination_reason'],'iteration_or_evaluation_limit')
        self.assertEqual(learned.last_fit['point']['objective_improvement'],0.)
        self.assertFalse(learned.last_fit['point']['made_objective_progress'])
        self.assertIn('not convergence',learned.last_fit['success_semantics'])
        self.assertIn('neither parameter recovery',learned.last_fit['learning_diagnostics']['scope'])

    def test_off_grid_continuous_joint_recovery_with_sufficient_probabilistic_data(self):
        # Known temperature and sufficient stochastic replies identify utility
        # differences beyond mere deterministic ordering. This is NOT a claim
        # that fifteen binary replies identify thousands of arbitrary values.
        rng=np.random.default_rng(7)
        weights=np.array([.65,.35]);powers=np.array([.73,1.87])
        a=rng.uniform(.02,.98,(10000,2));b=rng.uniform(.02,.98,(10000,2))
        gap=(a**powers)@weights-(b**powers)@weights
        choices=np.where(rng.random(len(a))<expit(20*gap),1,-1)
        learned=self.learner(seed=7,ensemble_size=1,fit_steps=500,ensemble_steps=1,regularization=1e-5,temperature=20.)
        learned.observe_many(a,b,choices)
        np.testing.assert_allclose(learned.weights,weights,atol=.02)
        np.testing.assert_allclose(learned.powers,powers,atol=.12)
        heldout=rng.uniform(.02,.98,(500,2))
        true=(heldout**powers)@weights
        prior=(heldout**1.55).mean(axis=1)
        fitted=learned.predict(heldout)
        self.assertLess(np.mean((fitted-true)**2),np.mean((prior-true)**2)/10)
        self.assertFalse(np.isin(learned.powers,[.5,1.,2.]).any())

    def test_one_dimensional_deterministic_order_does_not_identify_power(self):
        x=np.array([[.05],[.3],[.8]])
        low=JointUtilityLearner(1,(.2,3.),prior={"powers":[.41]},ensemble_size=1)
        high=JointUtilityLearner(1,(.2,3.),prior={"powers":[2.63]},ensemble_size=1)
        self.assertTrue(np.array_equal(np.argsort(low.predict(x)),np.argsort(high.predict(x))))
        self.assertGreater(abs(low.powers[0]-high.powers[0]),2.)

    def test_high_confidence_dominance_does_not_force_an_artificial_power_shift(self):
        learned=self.learner(temperature=2000.)
        before=learned.estimate.copy()
        learned.observe([.9,.9],[.1,.1],1)
        np.testing.assert_allclose(learned.estimate,before,atol=1e-12,rtol=0.)

    def test_observation_failure_rolls_back_values_data_and_random_stream(self):
        learned=self.learner()
        learned.observe([.7,.2],[.3,.8],1)
        old_estimate=learned.estimate.copy();old_particles=learned.particles.copy()
        old_fit=copy.deepcopy(learned.last_fit);old_rng=copy.deepcopy(learned.rng.bit_generator.state)
        with patch.object(learned,"_minimize",side_effect=RuntimeError("forced optimizer failure")):
            with self.assertRaisesRegex(RuntimeError,"forced optimizer"):
                learned.observe([.1,.9],[.8,.2],-1)
        np.testing.assert_array_equal(learned.estimate,old_estimate)
        np.testing.assert_array_equal(learned.particles,old_particles)
        self.assertEqual(learned.observation_count,1)
        self.assertEqual(learned.last_fit,old_fit)
        self.assertEqual(learned.rng.bit_generator.state,old_rng)

    def test_predictions_match_parameterized_utility_and_keep_all_attributes(self):
        learned=self.learner()
        X=np.array([[0.,0.],[1.,1.],[.2,.8],[.9,.1]])
        np.testing.assert_allclose(learned.predict(X,batch_rows=1),(X**learned.powers)@learned.weights)
        ensemble=learned.predict_particles(X,batch_rows=2)
        self.assertEqual(ensemble.shape,(2,4))
        for index in range(2):
            np.testing.assert_allclose(ensemble[index],(X**learned.particle_powers[index])@learned.particle_weights[index])
        np.testing.assert_allclose(ensemble[:,0],0.)
        np.testing.assert_allclose(ensemble[:,1],1.)
        self.assertEqual(learned.uncertainty().shape,(4,))

    def test_5000_raw_attributes_no_dense_coefficient_hessian(self):
        learned=JointUtilityLearner(5000,(.51,1.53),ensemble_size=2,fit_steps=4,ensemble_steps=2)
        a=np.linspace(.01,.99,5000);b=np.linspace(.8,.1,5000)
        learned.observe(a,b,1)
        self.assertEqual(learned.estimate.shape,(10000,))
        self.assertEqual(learned.particles.shape,(2,10000))
        self.assertTrue(np.isfinite(learned.weights).all())
        self.assertAlmostEqual(learned.weights.sum(),1.)
        self.assertTrue(np.all(learned.powers>=.51))
        self.assertTrue(np.all(learned.powers<=1.53))
        for value in learned.__dict__.values():
            if isinstance(value,np.ndarray):self.assertNotEqual(value.shape,(10000,10000))

    def test_observable_mass_and_curvature_feedback(self):
        learned=JointUtilityLearner(3,(.4,2.7),ensemble_size=1,fit_steps=100,ensemble_steps=1)
        original_prior=learned._prior.copy()
        learned.initialize_mass_feedback([2,0,1],[.25,0.,1.],[.5,.25,1.],reference=2)
        np.testing.assert_array_equal(learned._prior,original_prior)
        self.assertGreater(learned.weights[2],learned.weights[0])
        self.assertGreater(learned.weights[0],learned.weights[1])
        learned.add_curvature_evidence(0,"diminishing")
        learned.fit()
        self.assertLess(learned.powers[0],1.55)
        self.assertEqual(len(learned.mass_orders),2)
        self.assertEqual(len(learned.mass_ratios),2)

    def test_invalid_inputs_do_not_create_observations(self):
        learned=self.learner()
        for a,b,choice in [([np.nan,.2],[.3,.8],1),([-1.,.2],[.3,.8],1),([.2,.3],[.1,.8],True),([.2,.3],[.1,.8],2)]:
            with self.subTest(a=a,choice=choice),self.assertRaises(ValueError):learned.observe(a,b,choice)
        self.assertEqual(learned.observation_count,0)
        with self.assertRaises(ValueError):learned.add_mass_order(0,0)
        with self.assertRaises(ValueError):learned.add_mass_ratio(0,1,-.1,.5)
        with self.assertRaises(ValueError):learned.add_curvature_evidence(5,"concave")
        with self.assertRaises(ValueError):learned.predict([[2.,0.]])
        untouched=learned.weights.copy()
        with self.assertRaises(ValueError):learned.initialize_mass_feedback([0,1],[0.],[1.])
        self.assertEqual(learned.mass_orders,[])
        np.testing.assert_array_equal(learned.weights,untouched)

    def test_coordinate_prior_precision_does_not_vanish_with_dimension(self):
        penalty=[]
        for d in [16,512,5000]:
            learned=JointUtilityLearner(d,(.4,2.7),ensemble_size=1,regularization=.03)
            start=learned._prior.copy()
            point=start.copy();point[0]+=.2;point[1]-=.2
            point[d]+=.3;point[d+1]-=.3
            value,gradient=learned._objective(point)
            base=learned._objective(start)[0]
            penalty.append(value-base)
            self.assertAlmostEqual(gradient[0],.03*.2,places=12)
            self.assertAlmostEqual(gradient[1],-.03*.2,places=12)
            self.assertAlmostEqual(gradient[d],.03*.3,places=12)
        np.testing.assert_allclose(penalty,penalty[0],rtol=1e-12,atol=1e-12)

    def test_global_power_prior_and_ensemble_uncertainty_remain_dimension_stable(self):
        penalties=[]
        for d in [16,512,5000]:
            learned=JointUtilityLearner(d,(.4,2.7),ensemble_size=32,regularization=.03)
            point=learned._prior.copy();point[d:]+=.7
            value,gradient=learned._objective(point)
            penalties.append(value-learned._objective(learned._prior)[0])
            self.assertAlmostEqual(gradient[d:].sum(),.03*.7,places=12)
            global_proposals=learned._ensemble_priors[:,d:].mean(axis=1)
            self.assertGreater(global_proposals.std(),.5)
        np.testing.assert_allclose(penalties,penalties[0],rtol=1e-12,atol=1e-12)

    def test_fourteen_unstructured_comparisons_do_not_create_a_spurious_dominant_attribute(self):
        d=500;rng=np.random.default_rng(9231)
        learned=JointUtilityLearner(d,(.4,2.7),ensemble_size=2,fit_steps=60,ensemble_steps=2)
        # Random, mutually unrelated replies carry no designed dominant-feature
        # evidence. This probes regularization, not truth-parameter accuracy.
        a=rng.random((14,d));b=rng.random((14,d));choices=rng.choice([-1,1],size=14)
        learned.observe_many(a,b,choices)
        self.assertLess(learned.weights.max(),.03)
        self.assertEqual(learned.learner_revision,"hierarchical-dimension-consistent-prior-v2")
        self.assertEqual(learned.last_fit["prior_precision"],"per-coordinate sum; no division by raw dimension")

    def test_shared_curvature_can_update_at_large_dimension_without_grouping_truth(self):
        for d in [16,512,5000]:
            learned=JointUtilityLearner(d,(.4,2.7),ensemble_size=1,fit_steps=60,ensemble_steps=1)
            prior_mean=float(learned.powers.mean())
            a=np.tile([.1,.8],d//2);b=np.tile([.4,.6],d//2)
            # This observed tradeoff changes direction with curvature; a shared
            # power update can explain it without concentrating one coordinate.
            self.assertGreater(learned.predict([a,b])[0]-learned.predict([a,b])[1],0.)
            learned.observe(a,b,-1)
            self.assertLess(learned.powers.mean(),prior_mean-.05)
            self.assertLess(learned.predict([a,b])[0]-learned.predict([a,b])[1],0.)
            self.assertEqual(learned.powers.shape,(d,))
            self.assertTrue(np.all(learned.powers>=.4))
            self.assertTrue(np.all(learned.powers<=2.7))


if __name__=="__main__":unittest.main()
