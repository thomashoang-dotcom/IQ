"""Threaded ensemble fits preserve the serial objective, RNG and member order."""
import copy
import threading
import unittest
from unittest.mock import patch

import numpy as np

from utility_compare.joint_learner import JointUtilityLearner


class JointEnsembleParallelTests(unittest.TestCase):
    def make_learner(self, workers):
        learner=JointUtilityLearner(6,(.5,1.5),seed=52,ensemble_size=4,
                                    fit_steps=25,ensemble_steps=8,ensemble_workers=workers)
        learner.add_mass_order(0,3)
        learner.add_curvature_evidence(2,"diminishing")
        return learner

    def test_threaded_fit_preserves_parameters_rng_and_predictions_across_updates(self):
        serial=self.make_learner(1);threaded=self.make_learner(3)
        rng=np.random.default_rng(43)
        catalog=rng.uniform(.02,.98,(12,6))
        for count in (0,1,4):
            if count:
                a=rng.uniform(.02,.98,(count,6));b=rng.uniform(.02,.98,(count,6))
                choices=rng.choice([-1,1],size=count)
                serial.observe_many(a,b,choices);threaded.observe_many(a,b,choices)
            else:
                serial.fit();threaded.fit()
            np.testing.assert_array_equal(threaded.estimate,serial.estimate)
            np.testing.assert_array_equal(threaded.particles,serial.particles)
            np.testing.assert_array_equal(threaded.predict_particles(catalog),serial.predict_particles(catalog))
            self.assertEqual(threaded.rng.bit_generator.state,serial.rng.bit_generator.state)
            self.assertEqual(threaded.last_fit["point"],serial.last_fit["point"])
            self.assertEqual(threaded.last_fit["ensemble_workers_used"],3)

    def test_workers_execute_concurrently_without_reordering_members(self):
        learner=self.make_learner(2)
        original=learner._minimize
        barrier=threading.Barrier(2)
        lock=threading.Lock();thread_ids=set()

        def observed_minimize(start,prior,weights,steps):
            if prior is not learner._prior:
                with lock:thread_ids.add(threading.get_ident())
                barrier.wait(timeout=5.)
            return original(start,prior,weights,steps)

        with patch.object(learner,"_minimize",side_effect=observed_minimize):
            learner.observe([.1,.8,.2,.7,.3,.6],[.5,.4,.5,.4,.5,.4],1)
        self.assertEqual(len(thread_ids),2)
        self.assertEqual(learner.last_fit["ensemble_workers_used"],2)

    def test_member_failure_rolls_back_observations_parameters_and_rng(self):
        learner=self.make_learner(2)
        learner.observe([.1,.8,.2,.7,.3,.6],[.5,.4,.5,.4,.5,.4],1)
        old_estimate=learner.estimate.copy();old_particles=learner.particles.copy()
        old_rng=copy.deepcopy(learner.rng.bit_generator.state)
        old_fit=copy.deepcopy(learner.last_fit);old_count=learner.observation_count
        original=learner._minimize

        def fail_member(start,prior,weights,steps):
            if prior is not learner._prior:
                raise RuntimeError("ensemble member failed")
            return original(start,prior,weights,steps)

        with patch.object(learner,"_minimize",side_effect=fail_member):
            with self.assertRaisesRegex(RuntimeError,"ensemble member failed"):
                learner.observe([.8,.1,.7,.2,.6,.3],[.4,.5,.4,.5,.4,.5],-1)
        np.testing.assert_array_equal(learner.estimate,old_estimate)
        np.testing.assert_array_equal(learner.particles,old_particles)
        self.assertEqual(learner.rng.bit_generator.state,old_rng)
        self.assertEqual(learner.last_fit,old_fit)
        self.assertEqual(learner.observation_count,old_count)

    def test_worker_count_is_validated_and_pool_is_bounded_by_ensemble(self):
        for workers in (0,-1,True,1.5):
            with self.subTest(workers=workers),self.assertRaises(ValueError):
                self.make_learner(workers)
        learner=self.make_learner(100)
        learner.fit()
        self.assertEqual(learner.last_fit["ensemble_workers_requested"],100)
        self.assertEqual(learner.last_fit["ensemble_workers_used"],4)


if __name__=="__main__":unittest.main()
