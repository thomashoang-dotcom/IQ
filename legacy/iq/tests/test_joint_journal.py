"""Compact journals preserve charged answers and exact fitted-state recovery."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from utility_compare import joint_progress as progress
from utility_compare.joint_learner import JointUtilityLearner


class JournalFixture:
    def __init__(self,d=3):
        self.X=np.random.default_rng(492).random((32,d))
        self.identity={"source":"journal-fixture-v1","catalog_sha256":hashlib.sha256(self.X.tobytes()).hexdigest(),
            "n":len(self.X),"d":d,"questions":15,"power_range":[.5,1.5]}
        self.learner=JointUtilityLearner(d,(.5,1.5),seed=29,ensemble_size=2,fit_steps=4,ensemble_steps=2)
        self.learner.fit()
        self.policy=np.random.default_rng(71);self.acquisition=np.random.default_rng(81)
        self.history=[];self.asked=set();self.pending=None;self.elapsed=0.

    def args(self):
        return dict(identity=self.identity,learner=self.learner,policy_rng=self.policy,acquisition_rng=self.acquisition,
            history=self.history,asked=self.asked,parsed_preferences={"constraints":[]},applied_preferences={},
            initial_weights=np.full(self.learner.d,1/self.learner.d),initial_powers=np.ones(self.learner.d),
            interaction_seconds=self.elapsed,pending=self.pending)

    def prepare(self):
        while True:
            pair=tuple(map(int,self.acquisition.choice(len(self.X),size=2,replace=False)))
            if tuple(sorted(pair)) not in self.asked:break
        self.policy.random()
        self.pending={"pair":list(pair),"record":{"round":len(self.history)+1,
            "question_number":len(self.history)+2,"pair":list(pair),"wording":f"Choose T{pair[0]} or T{pair[1]}?"}}
        self.elapsed+=1.

    def answer(self):
        self.pending["choice"]=1
        self.elapsed+=1.

    def fit(self):
        a,b=self.pending["pair"];choice=self.pending["choice"]
        self.learner.observe(self.X[a],self.X[b],choice)
        record=copy.deepcopy(self.pending["record"])
        record.update(choice=choice,fit=copy.deepcopy(self.learner.last_fit))
        self.history.append(record);self.asked.add(tuple(sorted((a,b))));self.pending=None;self.elapsed+=1.


class JointJournalTests(unittest.TestCase):
    def setUp(self):
        progress._CACHE.clear();progress._PROCESS_PROFILE.clear()

    def test_fifteen_full_snapshots_and_twenty_eight_small_events(self):
        fixture=JournalFixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"new_progress.json"
            with patch.object(progress,"export_learner_state",wraps=progress.export_learner_state) as exported, \
                 patch.object(progress,"restore_learner_state",wraps=progress.restore_learner_state) as restored:
                progress.save_joint_progress(path,**fixture.args())
                for _ in range(14):
                    before=path.read_bytes()
                    fixture.prepare();progress.save_joint_progress(path,**fixture.args())
                    fixture.answer();progress.save_joint_progress(path,**fixture.args())
                    self.assertEqual(path.read_bytes(),before)
                    fixture.fit();progress.save_joint_progress(path,**fixture.args())
                self.assertEqual(exported.call_count,15)
                self.assertEqual(restored.call_count,15)
            stats=progress.progress_statistics(path,identity=fixture.identity)
            self.assertEqual(stats["full_snapshot_writes"],15)
            self.assertEqual(stats["journal_writes"],28)
            self.assertEqual(stats["session_full_snapshot_writes"],15)
            self.assertEqual(stats["session_journal_writes"],28)
            self.assertGreater(stats["full_snapshot_payload_bytes"],stats["journal_payload_bytes"])
            progress._CACHE.clear()
            recovered=progress.load_joint_progress(path,identity=fixture.identity)
            self.assertEqual(len(recovered["history"]),14)
            np.testing.assert_array_equal(progress.restore_learner_state(recovered["learner"]).estimate,fixture.learner.estimate)
            self.assertIsNone(recovered["pending"])
            self.assertEqual(progress.progress_statistics(path,identity=fixture.identity)["full_snapshot_writes"],15)

    def test_answered_pending_restores_without_reconstruction_on_write(self):
        fixture=JournalFixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"progress.json"
            progress.save_joint_progress(path,**fixture.args());before=path.read_bytes()
            with patch.object(progress,"export_learner_state",side_effect=AssertionError("No large state export for pending changes")), \
                 patch.object(progress,"restore_learner_state",side_effect=AssertionError("No learner reconstruction for pending changes")):
                fixture.prepare();progress.save_joint_progress(path,**fixture.args())
                fixture.answer();progress.save_joint_progress(path,**fixture.args())
            self.assertEqual(path.read_bytes(),before)
            progress._CACHE.clear()
            recovered=progress.load_joint_progress(path,identity=fixture.identity)
            self.assertEqual(recovered["pending"],fixture.pending)
            self.assertEqual(recovered["acquisition_rng"],fixture.acquisition.bit_generator.state)
            self.assertEqual(recovered["policy_rng"],fixture.policy.bit_generator.state)
            self.assertEqual(recovered["interaction_seconds"],fixture.elapsed)
            restored=progress.restore_learner_state(recovered["learner"])
            a,b=recovered["pending"]["pair"]
            restored.observe(fixture.X[a],fixture.X[b],recovered["pending"]["choice"])
            fixture.fit()
            np.testing.assert_array_equal(restored.estimate,fixture.learner.estimate)
            np.testing.assert_array_equal(restored.particles,fixture.learner.particles)

    def test_snapshot_commit_acknowledges_old_journal_without_clearing_it(self):
        fixture=JournalFixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"progress.json"
            progress.save_joint_progress(path,**fixture.args())
            fixture.prepare();progress.save_joint_progress(path,**fixture.args())
            fixture.answer();progress.save_joint_progress(path,**fixture.args())
            journal=path.with_name(path.name+".journal.json");old=journal.read_bytes()
            fixture.fit();progress.save_joint_progress(path,**fixture.args())
            self.assertEqual(journal.read_bytes(),old)
            progress._CACHE.clear()
            recovered=progress.load_joint_progress(path,identity=fixture.identity)
            self.assertEqual(len(recovered["history"]),1)
            self.assertIsNone(recovered["pending"])

    def test_failed_compact_replace_preserves_previous_prepared_question(self):
        fixture=JournalFixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"progress.json"
            progress.save_joint_progress(path,**fixture.args())
            fixture.prepare();progress.save_joint_progress(path,**fixture.args())
            prepared=copy.deepcopy(fixture.pending)
            fixture.answer()
            with patch.object(progress.os,"replace",side_effect=OSError("journal replace failed")):
                with self.assertRaisesRegex(OSError,"replace failed"):progress.save_joint_progress(path,**fixture.args())
            progress._CACHE.clear()
            recovered=progress.load_joint_progress(path,identity=fixture.identity)
            self.assertEqual(recovered["pending"],prepared)
            self.assertEqual(progress.progress_statistics(path,identity=fixture.identity)["journal_writes"],1)
            self.assertFalse(list(Path(directory).glob("*.tmp")))

    def test_changed_parameters_with_same_observation_count_need_full_snapshot(self):
        fixture=JournalFixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"progress.json"
            progress.save_joint_progress(path,**fixture.args())
            fixture.learner._params[0]+=.1;fixture.learner._publish()
            progress.save_joint_progress(path,**fixture.args())
            self.assertEqual(progress.progress_statistics(path,identity=fixture.identity)["full_snapshot_writes"],2)
            recovered=progress.load_joint_progress(path,identity=fixture.identity)
            np.testing.assert_array_equal(progress.restore_learner_state(recovered["learner"]).estimate,fixture.learner.estimate)

    def test_changed_fitted_state_cannot_clear_a_durable_answer(self):
        fixture=JournalFixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"progress.json"
            progress.save_joint_progress(path,**fixture.args())
            fixture.prepare();progress.save_joint_progress(path,**fixture.args())
            fixture.answer();progress.save_joint_progress(path,**fixture.args())
            original=path.read_bytes()
            fixture.learner._params[0]+=.1;fixture.learner._publish()
            with self.assertRaisesRegex(progress.JointProgressError,"discard"):
                progress.save_joint_progress(path,**{**fixture.args(),"pending":None})
            self.assertEqual(path.read_bytes(),original)
            self.assertEqual(progress.load_joint_progress(path,identity=fixture.identity)["pending"],fixture.pending)

    def test_interrupted_snapshot_rename_uses_previous_generation_and_answer(self):
        fixture=JournalFixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"progress.json"
            progress.save_joint_progress(path,**fixture.args())
            fixture.prepare();progress.save_joint_progress(path,**fixture.args())
            fixture.answer();progress.save_joint_progress(path,**fixture.args())
            answered=copy.deepcopy(fixture.pending)
            fixture.fit()
            replace=progress.os.replace;calls=0
            def fail_commit(source,destination):
                nonlocal calls
                calls+=1
                if calls==2:raise OSError("interrupted after moving previous snapshot")
                return replace(source,destination)
            with patch.object(progress.os,"replace",side_effect=fail_commit):
                with self.assertRaisesRegex(OSError,"moving previous"):
                    progress.save_joint_progress(path,**fixture.args())
            self.assertFalse(path.exists())
            self.assertTrue(progress.has_joint_progress(path))
            progress._CACHE.clear()
            recovered=progress.load_joint_progress(path,identity=fixture.identity)
            self.assertEqual(recovered["pending"],answered)
            self.assertEqual(len(recovered["history"]),0)
            np.testing.assert_array_equal(progress.restore_learner_state(recovered["learner"]).estimate,
                progress.restore_learner_state(json.loads(path.with_name(path.name+".previous").read_text())["payload"]["learner"]).estimate)
            progress.save_joint_progress(path,**fixture.args())
            self.assertTrue(path.is_file())
            self.assertIsNone(progress.load_joint_progress(path,identity=fixture.identity)["pending"])

    def test_durable_answer_cannot_be_dropped_changed_or_reversed(self):
        fixture=JournalFixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"progress.json"
            progress.save_joint_progress(path,**fixture.args())
            fixture.prepare();progress.save_joint_progress(path,**fixture.args())
            fixture.answer();progress.save_joint_progress(path,**fixture.args())
            valid=copy.deepcopy(fixture.pending)
            for bad in (None,{**valid,"choice":-1},{**valid,"pair":valid["pair"][::-1]}):
                with self.subTest(pending=bad),self.assertRaises(progress.JointProgressError):
                    progress.save_joint_progress(path,**{**fixture.args(),"pending":bad})
            self.assertEqual(progress.load_joint_progress(path,identity=fixture.identity)["pending"],valid)

    def test_corrupt_journal_is_not_silently_ignored(self):
        fixture=JournalFixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"progress.json"
            progress.save_joint_progress(path,**fixture.args())
            fixture.prepare();progress.save_joint_progress(path,**fixture.args())
            fixture.answer();progress.save_joint_progress(path,**fixture.args())
            journal=path.with_name(path.name+".journal.json")
            value=json.loads(journal.read_text());value["events"][-1]["body"]["metadata"]["pending"]["choice"]=-1
            journal.write_text(json.dumps(value));progress._CACHE.clear()
            with self.assertRaisesRegex(progress.JointProgressError,"checksum"):
                progress.load_joint_progress(path,identity=fixture.identity)

    def test_previous_snapshot_replays_committed_answer_before_new_pending_answer(self):
        fixture=JournalFixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"progress.json"
            progress.save_joint_progress(path,**fixture.args())
            fixture.prepare();progress.save_joint_progress(path,**fixture.args())
            fixture.answer();progress.save_joint_progress(path,**fixture.args())
            fixture.fit();progress.save_joint_progress(path,**fixture.args())
            first_estimate=fixture.learner.estimate.copy()
            fixture.prepare();progress.save_joint_progress(path,**fixture.args())
            fixture.answer();progress.save_joint_progress(path,**fixture.args())
            latest_pending=copy.deepcopy(fixture.pending)
            path.write_text('{"incomplete":');progress._CACHE.clear()
            with self.assertRaisesRegex(progress.JointProgressError,"pair_resolver"):
                progress.load_joint_progress(path,identity=fixture.identity)
            recovered=progress.load_joint_progress(path,identity=fixture.identity,
                pair_resolver=lambda a,b:(fixture.X[a],fixture.X[b]))
            self.assertEqual(len(recovered["history"]),1)
            self.assertEqual(recovered["pending"],latest_pending)
            np.testing.assert_array_equal(progress.restore_learner_state(recovered["learner"]).estimate,first_estimate)
            self.assertTrue(path.is_file())
            self.assertTrue(progress.has_joint_progress(path))


if __name__=="__main__":unittest.main()
