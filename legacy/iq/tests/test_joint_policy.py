"""REINFORCE contracts for unknown continuous weights and powers."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from utility_compare import joint_policy as policy


class ObservableCatalog:
    def __init__(self, X): self.X = X
    @property
    def X_numeric(self): raise AssertionError("The policy cannot read the IOD input")
    @property
    def truth(self): raise AssertionError("Hidden utility parameters are not policy observations")
    @property
    def theta(self): raise AssertionError("No hidden coefficient access")


class ContinuousFixture:
    temperature = 20.
    def __init__(self, d):
        self.weights = np.full(d, 1/d)
        self.power_range=(.5,2.)
        self.powers = np.linspace(.73, 1.81, d)
        self.particle_weights = np.vstack([self.weights, self.weights * np.linspace(.5,1.5,d)])
        self.particle_weights /= self.particle_weights.sum(axis=1,keepdims=True)
        self.particle_powers = np.vstack([self.powers, self.powers[::-1]])
        self.largest_prediction = 0
    def predict(self, X):
        self.largest_prediction = max(self.largest_prediction,len(X))
        return np.power(X,self.powers) @ self.weights
    def predict_particles(self, X):
        self.largest_prediction = max(self.largest_prediction,len(X))
        return np.stack([np.power(X,p)@w for w,p in zip(self.particle_weights,self.particle_powers)])


class JointQuestionFeatureTests(unittest.TestCase):
    def test_features_use_continuous_parameter_predictions_and_no_oracle(self):
        X = np.random.default_rng(3).uniform(.01,.99,(12,4))
        catalog = ObservableCatalog(X); learner = ContinuousFixture(4)
        pairs, cache = policy.propose_joint_pairs(catalog,learner,{(0,1)},np.random.default_rng(8),8,return_scores=True)
        features = policy.joint_question_features(catalog,learner,pairs,.6,point_scores=cache)
        self.assertEqual(features.shape,(len(pairs),8))
        self.assertTrue(np.isfinite(features).all())
        self.assertNotIn((0,1),pairs)
        self.assertTrue(all(i<j for i,j in pairs))
        learner.particle_powers *= .8
        changed = policy.joint_question_features(catalog,learner,pairs,.6,point_scores=cache)
        self.assertFalse(np.array_equal(features,changed))
        np.testing.assert_allclose(features[:,-1],features[:,3]*.6)

    def test_large_catalog_acquisition_is_bounded_and_cache_avoids_full_scan(self):
        X = np.random.default_rng(4).uniform(.01,.99,(5000,7))
        learner = ContinuousFixture(7)
        pairs, cache = policy.propose_joint_pairs(ObservableCatalog(X),learner,set(),np.random.default_rng(12),
                                                 32,return_scores=True,acquisition_items=128)
        self.assertLessEqual(len(cache['indices']),128)
        self.assertLessEqual(learner.largest_prediction,128)
        features = policy.joint_question_features(ObservableCatalog(X),learner,pairs,.5,point_scores=cache)
        self.assertLessEqual(learner.largest_prediction,128)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(cache['scope'],'bounded_catalog_pool')
        self.assertTrue(set(np.asarray(pairs).ravel()).issubset(set(cache['indices'])))

    def test_exhaustion_and_invalid_inputs_are_explicit(self):
        X=np.array([[.2,.8],[.8,.2]])
        learner=ContinuousFixture(2)
        pairs=policy.propose_joint_pairs(X,learner,{(0,1)},np.random.default_rng(0))
        self.assertEqual(pairs,[])
        self.assertEqual(policy.joint_question_features(X,learner,[],.2).shape,(0,8))
        for invalid in (-.1,1.1,np.nan):
            with self.assertRaises(ValueError): policy.joint_question_features(X,learner,[(0,1)],invalid)
        with self.assertRaises(ValueError): policy.joint_question_features(X,learner,[(0,0)],.2)
        with self.assertRaises(ValueError): policy.joint_question_features(X,learner,[(0,3)],.2)


class ReinforceMathematicsTests(unittest.TestCase):
    def test_score_gradient_matches_independent_softmax_finite_difference(self):
        instance=policy.JointQuestionPolicy.__new__(policy.JointQuestionPolicy)
        instance.weights=np.arange(8,dtype=float)/10
        instance.rng=np.random.default_rng(1)
        features=np.random.default_rng(2).normal(size=(4,8))
        action,score,probability=instance.choose(features)
        def log_probability(weights):
            logits=features@weights;prob=np.exp(logits-logits.max());prob/=prob.sum()
            return np.log(prob[action])
        finite=[]
        for i in range(8):
            delta=np.zeros(8);delta[i]=1e-6
            finite.append((log_probability(instance.weights+delta)-log_probability(instance.weights-delta))/2e-6)
        np.testing.assert_allclose(score,finite,atol=1e-8)
        np.testing.assert_allclose(probability.sum(),1.)

    def test_reward_to_go_and_discounted_gradient_include_terminal_label(self):
        returns=policy.reward_to_go([1,2],3,.5)
        np.testing.assert_allclose(returns,[2.75,3.5])
        scores=np.array([[1.,2.],[3.,4.]])
        expected=scores[0]*(2.75-.25)+.5*scores[1]*(3.5-.25)
        np.testing.assert_allclose(policy.reinforce_gradient(scores,returns,.25,.5),expected)
        with self.assertRaises(ValueError):policy.reward_to_go([],0)
        with self.assertRaises(ValueError):policy.reinforce_gradient(scores,[1.])


class JointPolicyTrainingTests(unittest.TestCase):
    def test_training_is_reproducible_learned_and_accounts_for_range_question(self):
        with tempfile.TemporaryDirectory() as temporary:
            first=policy.train_joint_policy(Path(temporary)/'first.json',episodes=2,training_seed=13,train_d=3,horizon=2)
            second=policy.train_joint_policy(Path(temporary)/'second.json',episodes=2,training_seed=13,train_d=3,horizon=2)
            self.assertEqual(first.read_bytes(),second.read_bytes())
            payload=json.loads(first.read_text())
            self.assertEqual(payload['model_family'],policy.MODEL_FAMILY)
            self.assertEqual(payload['trained_update_count'],2)
            self.assertFalse(payload['evaluation_parameters_used'])
            self.assertFalse(np.array_equal(np.array(payload['weights']),policy.INITIAL_WEIGHTS))
            self.assertNotIn('powers',payload['training_config'])
            self.assertEqual(payload['training_config']['range_questions'],1)
            self.assertEqual(payload['training_config']['adaptive_horizon_max'],2)
            self.assertEqual(payload['training_config']['learner_regularization'],.1)
            self.assertEqual(payload['training_config']['prior_power_global_std'],1.)
            self.assertEqual(payload['training_config']['likelihood_temperature'],100.)
            self.assertEqual(payload['training_config']['acquisition_temperature'],'learner_calibrated')
            for episode in payload['training_log']:
                self.assertEqual(episode['range_questions'],1)
                self.assertEqual(episode['questions_total'],1+episode['adaptive_questions'])
                self.assertLessEqual(episode['questions_total'],3)
                self.assertIn('power_log_rmse',episode['final_metrics'])
                self.assertIn('weight_total_variation',episode['final_metrics'])
                self.assertIn('heldout_utility_rmse',episode['final_metrics'])
                self.assertIn('point_regret',episode['terminal_metrics'])
                self.assertEqual(episode['terminal_metrics']['membership_scope'],'continuous_range_feedback_outer')
                self.assertEqual(episode['terminal_metrics']['objective_revision'],policy.OBJECTIVE_REVISION)
                self.assertEqual(episode['terminal_metrics']['feedback_observations'],episode['adaptive_questions'])
                self.assertEqual(episode['adaptive_questions'],2)
                self.assertIn(episode['dimension'],payload['training_config']['training_dimensions'])
                self.assertIn('certificate_operation_proxy',episode['terminal_metrics'])
                self.assertIn('empirical_diagnostic_false_negatives',episode['terminal_metrics'])
            self.assertEqual(payload['training_log'][0]['baseline_previous'],0)
            self.assertEqual(payload['training_log'][1]['baseline_previous'],payload['training_log'][0]['baseline_updated'])
            loaded=policy.JointQuestionPolicy(first,seed=1)
            self.assertTrue(loaded.is_trained)
            with patch.object(policy,'train_joint_policy',side_effect=AssertionError('Valid cache should not train again')):
                self.assertEqual(policy.ensure_joint_policy(first,episodes=2,training_seed=13,train_d=3,horizon=2),first)
            with self.assertRaisesRegex(ValueError,'configuration differs'):
                policy.ensure_joint_policy(first,episodes=2,training_seed=14,train_d=3,horizon=2)

    def test_legacy_checkpoints_and_excessive_adaptive_budget_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'joint continuous'):
            policy.validate_joint_checkpoint({'schema_version':4,'weights':[0]*8})
        with tempfile.TemporaryDirectory() as temporary:
            for horizon in (0,15,16):
                with self.assertRaises(ValueError):
                    policy.ensure_joint_policy(Path(temporary)/'policy.json',episodes=1,train_d=3,horizon=horizon)

    def test_checkpoint_without_corrected_learner_revision_requires_retraining(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=policy.train_joint_policy(Path(temporary)/'policy.json',episodes=1,training_seed=17,train_d=3,horizon=1)
            payload=json.loads(path.read_text())
            self.assertEqual(payload['model_family'],policy.MODEL_FAMILY)
            self.assertEqual(payload['training_config']['learner_revision'],policy.LEARNER_REVISION)
            payload['training_config'].pop('learner_revision')
            with self.assertRaisesRegex(ValueError,'learner revision differs'):
                policy.validate_joint_checkpoint(payload)
            payload['training_config']['learner_revision']='dimension-weakened-prior-v1'
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError,'learner revision differs'):
                policy.ensure_joint_policy(path,episodes=1,training_seed=17,train_d=3,horizon=1)

    def test_training_cannot_label_an_old_learner_as_the_corrected_revision(self):
        with tempfile.TemporaryDirectory() as temporary, patch(
                'utility_compare.joint_learner.JointUtilityLearner',
                return_value=SimpleNamespace(learner_revision='dimension-weakened-v1')):
            with self.assertRaisesRegex(RuntimeError,'corrected dimension-consistent learner revision'):
                policy.train_joint_policy(Path(temporary)/'policy.json',episodes=1,train_d=3,horizon=1)

    def test_old_likelihood_temperature_checkpoint_requires_retraining(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=policy.train_joint_policy(Path(temporary)/'policy.json',episodes=1,training_seed=18,train_d=3,horizon=1)
            payload=json.loads(path.read_text())
            self.assertEqual(payload['training_config']['likelihood_temperature'],100.)
            payload['training_config']['likelihood_temperature']=20.
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError,'configuration differs'):
                policy.ensure_joint_policy(path,episodes=1,training_seed=18,train_d=3,horizon=1)

    def test_training_and_evaluation_streams_are_disjoint(self):
        config=policy._config(2,2026,3,2,.05)
        policy.verify_evaluation_seed(42,config)
        with self.assertRaisesRegex(ValueError,'catalog'):
            policy.verify_evaluation_seed(102026,config)
        with self.assertRaisesRegex(ValueError,'user'):
            policy.verify_evaluation_seed(42,config,user_seed=202026)
        with self.assertRaisesRegex(ValueError,'reward catalog'):
            policy.verify_evaluation_seed(402026,config)

    def test_terminal_membership_comes_from_certificate_without_true_parameter_inputs(self):
        learner=ContinuousFixture(2)
        X=np.array([[.2,.8],[.8,.2],[.1,.1]])
        history=[{'pair':[0,1],'choice':1}]
        calls=[]
        def certificate(values,bounds,epsilon,observations,**kwargs):
            calls.append((values.copy(),bounds,epsilon,observations,kwargs))
            self.assertEqual(observations,history)
            self.assertNotIn('true_scores',kwargs)
            self.assertNotIn('truth',kwargs)
            return {'selected':np.array([True,False,False]),'membership_scope':'continuous_range_feedback_outer',
                    'membership_certified':True,'lp_calls':2,'candidates_checked':1}
        with patch('utility_compare.joint_certified_membership.certified_joint_membership',side_effect=certificate):
            first=policy._terminal_metrics(learner,X,np.array([.6,.9,.1]),.05,observed_history=history)
            second=policy._terminal_metrics(learner,X,np.array([.9,.6,.1]),.05,observed_history=history)
        self.assertEqual(len(calls),2)
        self.assertEqual(first['selected_count'],1)
        self.assertEqual(first['false_negatives'],1)
        self.assertIsNone(first['realized_alpha_if_coverage_valid'])
        self.assertEqual(second['false_negatives'],0)
        self.assertEqual(first['membership_scope'],'continuous_range_feedback_outer')
        np.testing.assert_array_equal(calls[0][4]['point_scores'],calls[1][4]['point_scores'])
        np.testing.assert_array_equal(calls[0][4]['empirical_selected'],calls[1][4]['empirical_selected'])

    def test_actual_certified_terminal_reward_accounts_for_selectivity_and_cost(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=policy.train_joint_policy(Path(temporary)/'new.json',episodes=2,training_seed=73,train_d=4,horizon=2)
            payload=json.loads(path.read_text());config=payload['training_config']
            self.assertEqual(payload['schema_version'],2)
            self.assertEqual(config['objective_revision'],policy.OBJECTIVE_REVISION)
            self.assertEqual(config['training_dimensions'],[2,4,8,16])
            self.assertEqual(config['dimension_transfer_validation_status'],'not_established_by_training')
            self.assertEqual(len(config['certifier_identity']['source_sha256']),64)
            self.assertIn('joint_continuous_dual.py',config['certifier_identity']['source_files'])
            self.assertEqual([row['dimension'] for row in payload['training_log']],[2,4])
            for row in payload['training_log']:
                terminal=row['terminal_metrics']
                expected=-(config['point_regret_weight']*terminal['point_regret']
                    +config['spill_weight']*terminal['normalized_spill_diagnostic']
                    +config['coverage_shortfall_weight']*terminal['coverage_shortfall']
                    +config['returned_fraction_weight']*terminal['returned_fraction']
                    +config['false_positive_fraction_weight']*terminal['false_positive_fraction']
                    +config['certificate_operation_cost_weight']*terminal['certificate_operation_proxy'])
                self.assertAlmostEqual(expected,row['terminal_reward'])
                self.assertTrue(terminal['membership_certified'])
                self.assertEqual(terminal['feedback_observations'],2)
            payload['training_log'][0]['terminal_metrics']['membership_scope']='finite_ensemble_union_uncertified'
            with self.assertRaisesRegex(ValueError,'actual certified task'):
                policy.validate_joint_checkpoint(payload)

    def test_classifier_source_change_invalidates_reward_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=policy.train_joint_policy(Path(temporary)/'new.json',episodes=1,training_seed=74,train_d=3,horizon=1)
            payload=json.loads(path.read_text())
            identity=payload['training_config']['certifier_identity']
            changed={**identity,'source_sha256':'0'*64}
            with patch.object(policy,'_certifier_identity',return_value=changed):
                with self.assertRaisesRegex(ValueError,'configuration differs'):
                    policy.validate_joint_checkpoint(payload)


if __name__=='__main__':unittest.main()
