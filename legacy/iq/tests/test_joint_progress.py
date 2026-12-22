"""Exact observable-state recovery without repeated answers or truth channels."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from utility_compare.joint_learner import JointUtilityLearner
from utility_compare.joint_progress import (JointProgressError, export_learner_state,
    restore_learner_state, save_joint_progress, load_joint_progress)


class JointProgressTests(unittest.TestCase):
    def learner(self):
        learner = JointUtilityLearner(3, (.5, 1.5), seed=13, ensemble_size=3,
            fit_steps=50, ensemble_steps=4, prior={"weights": [.4, .35, .25],
                "powers": [.7, 1.15, 1.3], "weight_logit_std": 1.7,
                "power_logit_std": .8, "power_global_std": .6})
        learner.add_mass_order(0, 1)
        learner.add_mass_ratio(1, 0, .2, .9)
        learner.add_curvature_evidence(0, "concave")
        learner.observe([.8, .3, .2], [.2, .5, .6], 1)
        learner.observe([.1, .8, .4], [.7, .1, .6], -1)
        return learner

    def arguments(self, learner=None):
        learner = self.learner() if learner is None else learner
        return dict(identity={"source_sha256": "source-v1", "catalog_sha256": "catalog-v1",
                "model_identity": "pinned-model-v1", "checkpoint_sha256": "policy-v1",
                "n": 10, "d": 3, "questions": 15, "power_range": [.5, 1.5]},
            learner=learner, policy_rng=np.random.default_rng(71), acquisition_rng=np.random.default_rng(81),
            history=[{"pair": [2, 1], "choice": 1, "round": 1}, {"pair": [0, 3], "choice": -1, "round": 2}],
            asked={(1, 2), (0, 3)}, parsed_preferences={"constraints": []},
            applied_preferences={"mass_orders": 1, "mass_ratios": 1, "curvature": 1},
            initial_weights=np.full(3, 1 / 3), initial_powers=np.ones(3),
            interaction_seconds=12.75)

    def test_exact_parameter_prior_and_next_fit_parity(self):
        original = self.learner()
        state = export_learner_state(original)
        restored = restore_learner_state(json.loads(json.dumps(state)), ensemble_workers=2)
        for name in ("_params", "_prior", "_ensemble_params", "_ensemble_priors", "prior_scales",
                     "weights", "powers", "particle_weights", "particle_powers"):
            np.testing.assert_array_equal(getattr(original, name), getattr(restored, name), err_msg=name)
        self.assertEqual(original.power_global_std, restored.power_global_std)
        self.assertEqual(original.mass_orders, restored.mass_orders)
        self.assertEqual(original.mass_ratios, restored.mass_ratios)
        self.assertEqual(original.curvature_evidence, restored.curvature_evidence)
        self.assertEqual(original.last_fit, restored.last_fit)
        self.assertEqual(original.rng.bit_generator.state, restored.rng.bit_generator.state)
        # The resumed next answer uses the same bootstrap draws and objective;
        # no answered comparison is replayed and no extra fitting is inserted.
        original.observe([.8, .4, .1], [.3, .7, .6], 1)
        restored.observe([.8, .4, .1], [.3, .7, .6], 1)
        np.testing.assert_array_equal(original.estimate, restored.estimate)
        np.testing.assert_array_equal(original.particles, restored.particles)
        self.assertEqual(original.observation_count, 3)
        self.assertEqual(restored.observation_count, 3)
        self.assertEqual(original.rng.bit_generator.state, restored.rng.bit_generator.state)

    def test_atomic_roundtrip_rng_history_timing_and_answered_pending(self):
        args = self.arguments()
        args["checkpoint_io_seconds"] = 1.25
        args["pending"] = {"pair": [4, 6], "choice": -1, "record": {"wording": "Compare T4 and T6"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new_progress.json"
            self.assertIsNone(load_joint_progress(path, identity=args["identity"]))
            save_joint_progress(path, **args)
            recovered = load_joint_progress(path, identity=args["identity"])
            self.assertEqual(recovered["history"], args["history"])
            self.assertEqual({tuple(pair) for pair in recovered["asked"]}, args["asked"])
            self.assertEqual(recovered["interaction_seconds"], 12.75)
            self.assertEqual(recovered["checkpoint_io_seconds"], 1.25)
            self.assertEqual(recovered["pending"], args["pending"])
            restored = restore_learner_state(recovered["learner"])
            self.assertEqual(restored.observation_count, 2)
            for key in ("policy_rng", "acquisition_rng"):
                resumed_rng = np.random.default_rng()
                resumed_rng.bit_generator.state = recovered[key]
                np.testing.assert_array_equal(resumed_rng.random(25), args[key].random(25))
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_checkpoint_io_time_default_legacy_and_invalid_values(self):
        args = self.arguments()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            save_joint_progress(path, **args)
            self.assertEqual(load_joint_progress(path, identity=args["identity"])["checkpoint_io_seconds"], 0.)
            envelope = json.loads(path.read_text())
            del envelope["payload"]["checkpoint_io_seconds"]
            canonical = json.dumps(envelope["payload"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            envelope["payload_sha256"] = hashlib.sha256(canonical).hexdigest()
            path.write_text(json.dumps(envelope))
            self.assertEqual(load_joint_progress(path, identity=args["identity"])["checkpoint_io_seconds"], 0.)
            for value in (-1., float("inf"), True):
                with self.subTest(value=value), self.assertRaises(JointProgressError):
                    save_joint_progress(path, **args, checkpoint_io_seconds=value)

    def test_identity_corruption_and_partial_json_are_hard_errors(self):
        args = self.arguments()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new_progress.json"
            save_joint_progress(path, **args)
            valid = path.read_bytes()
            for key in ("source_sha256", "catalog_sha256", "model_identity", "checkpoint_sha256", "power_range"):
                identity = {**args["identity"], key: "changed"}
                with self.subTest(key=key), self.assertRaisesRegex(JointProgressError, "mismatch"):
                    load_joint_progress(path, identity=identity)
            envelope = json.loads(valid)
            envelope["payload"]["learner"]["params"][0] += .1
            path.write_text(json.dumps(envelope))
            with self.assertRaisesRegex(JointProgressError, "checksum"):
                load_joint_progress(path, identity=args["identity"])
            path.write_text('{"payload":')
            with self.assertRaisesRegex(JointProgressError, "incomplete|malformed"):
                load_joint_progress(path, identity=args["identity"])

    def test_failed_replace_preserves_last_complete_snapshot(self):
        args = self.arguments()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new_progress.json"
            save_joint_progress(path, **args)
            previous = path.read_bytes()
            with patch("utility_compare.joint_progress.os.replace", side_effect=OSError("simulated disconnect")):
                with self.assertRaisesRegex(OSError, "simulated disconnect"):
                    save_joint_progress(path, **{**args, "interaction_seconds": 20.})
            self.assertEqual(previous, path.read_bytes())
            self.assertEqual(load_joint_progress(path, identity=args["identity"])["interaction_seconds"], 12.75)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_allowlist_bounds_and_no_evaluator_truth(self):
        learner = self.learner()
        learner.true_weights = np.ones(3)  # An extra attribute is never serialized.
        state = export_learner_state(learner)
        self.assertNotIn("true_weights", json.dumps(state))
        unknown = copy.deepcopy(state); unknown["executable"] = "not accepted"
        with self.assertRaisesRegex(JointProgressError, "fields"):
            restore_learner_state(unknown)
        bad = copy.deepcopy(state); bad["params"].append(1.)
        with self.assertRaisesRegex(JointProgressError, "array"):
            restore_learner_state(bad)
        bad = copy.deepcopy(state); bad["params"][3] = 21.
        with self.assertRaisesRegex(JointProgressError, "guard"):
            restore_learner_state(bad)
        bad = copy.deepcopy(state); bad["observations"] = bad["observations"] * 8
        with self.assertRaisesRegex(JointProgressError, "fourteen"):
            restore_learner_state(bad)
        args = self.arguments(learner)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.json"
            for update in ({"history": []}, {"asked": {(0, 1)}},
                           {"parsed_preferences": {"true_powers": [1., 1., 1.]}}):
                with self.subTest(update=update), self.assertRaises(JointProgressError):
                    save_joint_progress(path, **{**args, **update})
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
