"""Continuous truth, varied raw data and independently reconstructed text."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from utility_compare.joint_data import (
    FAMILIES, JointCatalog, _generation_plan, attribute_names, draw_joint_matrix,
    make_joint_truth, parse_paragraph, preference_paragraph, prepare_joint_case,
    render_paragraph, score_values, simulate_range_answer,
)


class JointTruthTests(unittest.TestCase):
    def test_weights_and_individual_powers_are_fresh_continuous_unknowns(self):
        a=make_joint_truth(500,17);b=make_joint_truth(500,18);again=make_joint_truth(500,17)
        np.testing.assert_array_equal(a["weights"],again["weights"])
        np.testing.assert_array_equal(a["powers"],again["powers"])
        self.assertAlmostEqual(a["weights"].sum(),1.)
        self.assertTrue(np.all(a["weights"]>=0))
        lo,hi=a["power_range"]
        self.assertTrue(np.all((a["powers"]>=lo)&(a["powers"]<=hi)))
        self.assertEqual(len(np.unique(a["powers"])),500)
        self.assertTrue(np.any(~np.isin(a["powers"],[.5,1.,2.])) )
        self.assertFalse(np.array_equal(a["weights"],b["weights"]))
        self.assertFalse(np.array_equal(a["powers"],b["powers"]))
        self.assertNotEqual(a["power_range"],b["power_range"])

    def test_user_global_range_is_not_a_finite_dictionary_or_true_extrema(self):
        truth=make_joint_truth(100,22,power_range=(.5,1.5))
        answer=simulate_range_answer(truth)
        self.assertEqual(answer["power_range"],[.5,1.5])
        self.assertEqual(answer["question_cost"],1)
        self.assertGreater(float(truth["powers"].min()),.5)
        self.assertLess(float(truth["powers"].max()),1.5)
        self.assertNotIn("powers",answer)
        for interval in ((0.,1.),(1.,1.),(2.,1.),(-1.,2.),(np.nan,2.),(1.,np.inf),(.5,1.,2.)):
            with self.subTest(interval=interval),self.assertRaises(ValueError):make_joint_truth(3,4,power_range=interval)

    def test_declared_paragraph_evidence_is_limited_and_contains_no_parameter_values(self):
        truth=make_joint_truth(8,9,power_range=(.5,1.5));names=attribute_names(8)
        paragraph=preference_paragraph(truth,names)
        self.assertEqual(paragraph["question_cost"],0)
        self.assertEqual(len(paragraph["schema"]),3)
        self.assertLessEqual(len(paragraph["evidence"]),5)
        for evidence in paragraph["evidence"]:
            self.assertIn(evidence["quote"],paragraph["text"])
            if evidence["kind"]=="attribute_mass_order":
                i,j=names.index(evidence["more"]),names.index(evidence["less"])
                self.assertGreaterEqual(truth["weights"][i],truth["weights"][j])
            else:
                p=truth["powers"][names.index(evidence["attribute"])]
                self.assertTrue(p<1. if evidence["direction"]=="diminishing" else p>1.)
        for value in np.r_[truth["weights"],truth["powers"]]:self.assertNotIn(repr(float(value)),paragraph["text"])
        vague=preference_paragraph(truth,names,style="vague")
        self.assertEqual(vague["schema"],[])
        self.assertEqual(vague["evidence"],[])
        self.assertNotIn("attribute_",vague["text"])


class JointCatalogTests(unittest.TestCase):
    def test_every_family_is_block_invariant_and_seed_specific(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                a=draw_joint_matrix(17,7,33,distribution=family,block_rows=1)
                b=draw_joint_matrix(17,7,33,distribution=family,block_rows=8)
                np.testing.assert_array_equal(a,b)
                self.assertTrue(np.all((a>=0)&(a<=1)))
                self.assertFalse(np.array_equal(a,draw_joint_matrix(17,7,34,distribution=family)))
        families={_generation_plan(2,3,seed,"mixed")[1]["selected_family"] for seed in range(32)}
        self.assertEqual(families,set(FAMILIES))

    def test_full_text_roundtrip_and_scores_use_raw_continuous_powers(self):
        for family in FAMILIES:
            with self.subTest(family=family),tempfile.TemporaryDirectory() as directory:
                with prepare_joint_case(directory,9,6,seed=19,distribution=family,block_rows=2) as catalog:
                    expected=draw_joint_matrix(9,6,19,distribution=family,block_rows=7)
                    self.assertIsInstance(catalog.X,np.memmap)
                    np.testing.assert_array_equal(catalog.X,expected)
                    np.testing.assert_array_equal(catalog.X,catalog.X_numeric)
                    self.assertFalse(hasattr(catalog,"Phi"))
                    self.assertFalse((Path(directory)/"Phi_text.npy").exists())
                    for i in range(catalog.n):np.testing.assert_array_equal(parse_paragraph(catalog.read_paragraph(i),6),expected[i])
                    truth=make_joint_truth(6,82,power_range=(.371,1.973))
                    scores=catalog.scores(truth["weights"],truth["powers"],batch_rows=2)
                    np.testing.assert_allclose(scores,(expected**truth["powers"])@truth["weights"])
                    self.assertEqual(catalog.validate(check_paragraphs=True)["numeric_cells_checked"],54)
                    self.assertEqual(catalog.metadata["numeric_sha256"],catalog.metadata["text_extracted_sha256"])
                    self.assertFalse(catalog.metadata["utility_parameters_in_catalog"])
                    self.assertFalse(catalog.metadata["fixed_power_dictionary"])
                    self.assertEqual(catalog.metadata["feature_build_seconds"],0.)
                    self.assertEqual(catalog.metadata["input_seconds"],catalog.metadata["input_extraction_seconds"])
                    self.assertGreaterEqual(catalog.metadata["numeric_generation_seconds"],0.)
                    self.assertGreaterEqual(catalog.metadata["paragraph_serialization_seconds"],0.)
                    mapping=catalog.X._mmap
                self.assertTrue(mapping.closed)

    def test_float_precision_arbitrary_fact_order_and_invalid_text_fail_closed(self):
        values=np.array([.12345678901234568,0.,1.,np.nextafter(.5,1.)])
        text=render_paragraph(2,values)
        np.testing.assert_array_equal(parse_paragraph(text,4),values)
        reversed_text="; ".join(f"attribute_{i:05d}={float(values[i])!r}" for i in reversed(range(4)))
        np.testing.assert_array_equal(parse_paragraph(reversed_text,4),values)
        for bad in [text.replace("attribute_00000","attribute_00001"),text.replace("attribute_00000","attribute_00009"),
                    text.replace("attribute_00001=0.0; ",""),text.replace("attribute_00000=0.12345678901234568","attribute_00000=nan")]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):parse_paragraph(bad,4)

    def test_tampering_and_stale_or_legacy_work_directories_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            catalog=prepare_joint_case(directory,5,3,seed=7);catalog.close()
            with self.assertRaises(ValueError):prepare_joint_case(directory,5,3,seed=8)
            edited=np.load(Path(directory)/"X_text.npy",mmap_mode="r+")
            edited[0,0]=.123;edited.flush();edited._mmap.close()
            with JointCatalog(directory) as catalog:
                with self.assertRaisesRegex(ValueError,"differ"):catalog.validate()
        with tempfile.TemporaryDirectory() as directory:
            np.save(Path(directory)/"Phi_text.npy",np.ones((2,2)))
            with self.assertRaisesRegex(ValueError,"legacy"):prepare_joint_case(directory,5,3,seed=7)
        with tempfile.TemporaryDirectory() as directory:
            catalog=prepare_joint_case(directory,5,3,seed=7);catalog.close()
            with (Path(directory)/"catalog.jsonl").open("ab") as stream:stream.write(b"extra\n")
            with JointCatalog(directory) as catalog:
                with self.assertRaisesRegex(ValueError,"paragraph hash"):catalog.validate(check_paragraphs=True)

    def test_invalid_generation_and_scoring_inputs_are_not_silently_repaired(self):
        for args in [(1,3,3),(3,0,3),(3,3,-1),(3,True,3)]:
            with self.subTest(args=args),self.assertRaises(ValueError):draw_joint_matrix(*args)
        with self.assertRaises(ValueError):draw_joint_matrix(3,3,3,distribution="fixed")
        X=np.array([[.2,.8],[.4,.5]])
        for weights,powers in [([.5,.5],[0.,1.]),([.5,.5],[1.,np.inf]),([1.,1.],[1.,1.]),([-.1,1.1],[1.,1.])]:
            with self.subTest(weights=weights,powers=powers),self.assertRaises(ValueError):score_values(X,weights,powers)
        with self.assertRaises(ValueError):score_values(X*3,[.5,.5],[.731,1.329])

    def test_wide_raw_catalog_has_no_hidden_utility_features(self):
        with tempfile.TemporaryDirectory() as directory,prepare_joint_case(directory,5,5000,seed=42) as catalog:
            self.assertEqual(catalog.X.shape,(5,5000))
            self.assertEqual(len(catalog.names),5000)
            self.assertEqual(len(parse_paragraph(catalog.read_paragraph(0),5000)),5000)
            self.assertNotIn("powers",catalog.metadata)
            self.assertNotIn("weights",catalog.metadata)
            self.assertNotIn("dictionary",catalog.metadata)


if __name__=="__main__":unittest.main()
