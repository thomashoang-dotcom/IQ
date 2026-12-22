"""Grounded prose extraction rejects unsupported facts and preserves semantics."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from utility_compare.text_ingestion import EXAMPLE_SCHEMA,extract_record,normalize_records,schema_digest


class RealisticTextTests(unittest.TestCase):
    def fact(self,text,name):
        return next(fact for fact in extract_record("test",text,EXAMPLE_SCHEMA)["facts"] if fact["attribute"]==name)

    def test_unit_conversion_word_numbers_and_cost_reversal_are_explicit(self):
        text="Price is nine hundred dollars. Battery life is 720 minutes. Weight is 1200 grams. Aluminum chassis."
        result=extract_record("product",text,EXAMPLE_SCHEMA)
        self.assertTrue(result["complete"])
        normalized=normalize_records([result],EXAMPLE_SCHEMA)
        np.testing.assert_allclose(normalized["matrix"],[[.6,2/3,.9,1.]],rtol=0.,atol=1e-12)
        self.assertEqual(self.fact(text,"price")["direction"],"cost")
        self.assertEqual(self.fact(text,"battery")["direction"],"benefit")
        for fact in result["facts"]:
            begin,end=fact["source_span"]
            self.assertEqual(text[begin:end],fact["source_quote"])
        self.assertEqual(result["preference_constraints"],[])

    def test_missing_negated_unknown_and_approximate_facts_are_never_zero_filled(self):
        cases=[("Price has not been provided.","price","missing"),
            ("Battery is not twelve hours.","battery","negated"),
            ("Battery is about twelve hours.","battery","ambiguous"),
            ("Battery is no less than twelve hours.","battery","ambiguous"),
            ("Battery lasts 8-12 hours.","battery","ambiguous"),
            ("Weight is fourteen stones.","weight","unsupported_or_missing_measurement"),
            ("Carbon fiber chassis.","chassis","unknown_category"),
            ("The chassis is not plastic.","chassis","negated"),
            ("Price is $2000.","price","out_of_bounds")]
        for text,name,status in cases:
            with self.subTest(text=text):
                fact=self.fact(text,name)
                self.assertEqual(fact["status"],status)
                self.assertIsNone(fact["canonical_value"])
                self.assertIsNone(fact["normalized_value"])
                with self.assertRaisesRegex(ValueError,"no imputation"):
                    normalize_records([extract_record("test",text,EXAMPLE_SCHEMA)],EXAMPLE_SCHEMA)

    def test_duplicate_equivalent_units_agree_but_conflicts_are_retained(self):
        fact=self.fact("Weight is 1.2 kg. Mass is 1200 grams.","weight")
        self.assertEqual(fact["status"],"resolved")
        self.assertEqual(len(fact["evidence"]),2)
        for text,name in (("Price is $900. Cost is $1100.","price"),
                          ("Price is $900. Price is not $900.","price"),
                          ("Aluminum chassis. Chassis is not aluminum.","chassis")):
            with self.subTest(text=text):
                conflict=self.fact(text,name)
                self.assertEqual(conflict["status"],"conflict")
                self.assertIsNone(conflict["normalized_value"])

    def test_cooccurring_numbers_and_categories_are_not_factual_relations(self):
        battery=self.fact("The battery is praised while my shifts last twelve hours.","battery")
        self.assertNotEqual(battery["status"],"resolved")
        material=self.fact("The chassis owner likes plastic furniture.","chassis")
        self.assertNotEqual(material["status"],"resolved")
        self.assertNotEqual(self.fact("Weight is two and three kg.","weight")["status"],"resolved")

    def test_model_proposals_require_matching_literal_quote_and_cannot_resolve_conflicts(self):
        proposals=[{"attribute":"price","canonical_value":900.,"unit":"USD","source_quote":"Price is $900."},
            {"attribute":"price","canonical_value":1100.,"source_quote":"Price is $900."},
            {"attribute":"price","canonical_value":900.,"source_quote":"The price is $900."},
            {"attribute":"price","canonical_value":900.,"direction":"benefit","source_quote":"Price is $900."}]
        result=extract_record("test","Price is $900.",EXAMPLE_SCHEMA,proposals=proposals)
        validated=result["model_proposal_validation"]
        self.assertEqual([entry["accepted"] for entry in validated],[True,False,False,False])
        conflict=extract_record("test","Price is $900. Cost is $1100.",EXAMPLE_SCHEMA,proposals=proposals[:1])
        self.assertFalse(conflict["model_proposal_validation"][0]["accepted"])
        self.assertEqual(conflict["facts"][0]["status"],"conflict")

    def test_normalization_identity_and_source_evidence_reject_tampering(self):
        text="Price is $900. Battery lasts twelve hours. Weight is 1.2 kg. Aluminum chassis."
        result=extract_record("A",text,EXAMPLE_SCHEMA)
        for key,value in (("normalized_value",.9),("source_quote","A fabricated quote"),("direction","benefit")):
            changed=copy.deepcopy(result);changed["facts"][0][key]=value
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"source evidence|normalized"):
                normalize_records([changed],EXAMPLE_SCHEMA)
        alternate=copy.deepcopy(EXAMPLE_SCHEMA);alternate[0]["upper"]=1600.
        self.assertNotEqual(schema_digest(alternate),schema_digest(EXAMPLE_SCHEMA))
        with self.assertRaisesRegex(ValueError,"identity"):
            normalize_records([result],alternate)

    def test_independent_reference_suite_and_actual_downstream_pipeline(self):
        from validation.realistic_text_validation import run_validation
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"text.json";report=run_validation(path)
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text())["parser_revision"],report["parser_revision"])
        self.assertTrue(report["passed"])
        self.assertEqual(report["records"],18)
        self.assertEqual(report["metrics"]["correct_fields"],72)
        self.assertEqual(report["metrics"]["unsafe_resolutions"],0)
        self.assertEqual(report["metrics"]["unresolved_expected"],10)
        self.assertEqual(report["metrics"]["unresolved_preserved"],10)
        self.assertTrue(report["downstream"]["primary_membership_identical"])
        self.assertTrue(report["downstream"]["empirical_membership_identical"])
        self.assertTrue(report["downstream"]["weights_estimates_equivalent_at_1e_10"])
        self.assertTrue(report["downstream"]["powers_estimates_equivalent_at_1e_10"])
        self.assertFalse(report["general_prose_comprehension_established"])
        self.assertFalse(report["local_llm_exercised"])
        for track in report["downstream"]["results"].values():
            for metric in track.values():
                if metric["false_negative"]:
                    self.assertIsNone(metric["formal_alpha"])


if __name__=="__main__":unittest.main()
