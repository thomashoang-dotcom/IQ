import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from utility_compare.joint_data import prepare_joint_case,make_joint_truth,score_values
from utility_compare.joint_experiment import case_seeds,run_joint_system
from utility_compare.joint_policy import ensure_joint_policy
from utility_compare.joint_text_catalog import GroundedTextCatalog
from utility_compare.text_ingestion import EXAMPLE_SCHEMA


class V4ContractTests(unittest.TestCase):
    def test_case_streams_are_reproducible_distinct_across_sizes(self):
        self.assertEqual(case_seeds(5000,500,42),case_seeds(5000,500,42))
        streams=[case_seeds(n,d,42) for n in (5000,10000,15000) for d in (500,1000,5000)]
        self.assertEqual(len({s["user_seed"] for s in streams}),9)
        self.assertEqual(len({s["catalog_seed"] for s in streams}),9)

    def test_untrusted_feedback_never_becomes_hard_membership_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);catalog=prepare_joint_case(root/"data",8,3,seed=82911,distribution="independent")
            truth=make_joint_truth(3,seed=83911,power_range=[.5,1.5]);scores=score_values(catalog.X,truth["weights"],truth["powers"])
            policy=ensure_joint_policy(root/"policy.json",episodes=2,training_seed=9918,train_d=3,horizon=14)
            from utility_compare import joint_experiment as engine
            actual=engine.certified_joint_membership;observed=[]
            def audited(X,rng,epsilon,history,**kw):
                observed.append((history,kw.get("parsed_preferences")))
                return actual(X,rng,epsilon,history,**kw)
            with patch.object(engine,"certified_joint_membership",side_effect=audited):
                result=run_joint_system(catalog,"0.5 to 1.5","",[],lambda i,j:-1 if scores[i]>=scores[j] else 1,
                    checkpoint=policy,questions=15,seed=42,backend="template",particles=2,fit_steps=8,
                    ensemble_steps=2,feedback_mode="untrusted",new_certify_seconds=.5)
            self.assertEqual(observed,[([],None)])
            self.assertEqual(result["questions_total"],15)
            gold=1.05*scores>=scores.max()-1e-12
            self.assertTrue(np.all(result["selected"][gold]))
            self.assertFalse(result["certificate_uses_feedback"])
            catalog.close()

    def test_grounded_text_view_preserves_normalization_and_original_provenance(self):
        records=[{"item_id":"laptop","text":"The price is $900. Battery lasts twelve hours. It weighs 1200 grams. The chassis is aluminum."}]
        catalog=GroundedTextCatalog(records,EXAMPLE_SCHEMA)
        np.testing.assert_allclose(catalog.X[0],[.6,2/3,.9,1.])
        self.assertIn("price=0.6",catalog.read_paragraph(0))
        self.assertEqual(catalog.extractions[0]["source_text"],records[0]["text"])
        self.assertTrue(all(f["source_quote"] for f in catalog.extractions[0]["facts"]))


if __name__=="__main__":unittest.main()
