import tempfile,unittest
from unittest.mock import patch
import numpy as np
from utility_compare.joint_language import parse_power_range,parse_user_preferences,apply_user_preferences,JointGraphContext
from utility_compare.joint_data import make_joint_truth,simulate_range_answer,preference_paragraph,prepare_joint_case
from utility_compare.joint_learner import JointUtilityLearner
from utility_compare.language import build_question,_valid_wording
from utility_compare.local_llm import LocalModelError,LocalOutputValidationError


class JointLanguageTests(unittest.TestCase):
    def test_wording_can_name_exact_retrieved_attributes_but_not_invent_numbers(self):
        self.assertTrue(_valid_wording('Do you prefer T0 or T1 when considering attribute_00341?',0,1,['attribute_00341'])[0])
        self.assertFalse(_valid_wording('Do you prefer T0 or T1 when considering attribute_00342?',0,1,['attribute_00341'])[0])
        self.assertFalse(_valid_wording('Do you prefer T0 or T1 with attribute_00341 equal to 0.7?',0,1,['attribute_00341'])[0])

    def test_range_is_read_from_one_explicit_answer_not_individual_truth(self):
        truth=make_joint_truth(5,seed=83,power_range=(.5,1.5))
        answer=simulate_range_answer(truth)
        self.assertEqual(answer['question_cost'],1)
        self.assertEqual(parse_power_range(answer['text']),(.5,1.5))
        for text in ['.5','0 to1.5','1.5 to.5','0.5 to1.5 and2','nan to1.5']:
            with self.subTest(text=text),self.assertRaises(ValueError):parse_power_range(text)

    def test_literal_orders_and_curvature_remain_soft_observed_evidence(self):
        names=['a','b','c']
        text='a is more important than b. a has diminishing returns across its normalized scale. b has accelerating returns across its normalized scale.'
        parsed=parse_user_preferences(text,names)
        learned=JointUtilityLearner(3,(.5,1.5),ensemble_size=2,fit_steps=50,ensemble_steps=3)
        counts=apply_user_preferences(learned,parsed,names)
        self.assertEqual(counts,{'mass_orders':1,'mass_ratios':0,'curvature':2})
        learned.fit()
        self.assertGreater(learned.weights[0],learned.weights[1])
        self.assertTrue(np.all((learned.powers>=.5)&(learned.powers<=1.5)))
        self.assertFalse(any(key in parsed for key in ('true_weights','true_powers')))

    def test_negated_and_uncertain_curvature_never_becomes_a_power_fact(self):
        for text in ['a has not diminishing returns across its normalized scale.',
                     'Maybe a has diminishing returns across its normalized scale.',
                     'If a has accelerating returns across its normalized scale, I would reconsider.']:
            with self.subTest(text=text):self.assertEqual(parse_user_preferences(text,['a'])['curvature'],[])

    def test_invalid_generated_content_falls_back_but_hardware_failure_stays_fatal(self):
        text='a is more important than b.'
        with patch('utility_compare.local_llm.generate_json',side_effect=LocalOutputValidationError('bad JSON')):
            parsed=parse_user_preferences(text,['a','b'],backend='huggingface')
        self.assertEqual(len(parsed['constraints']),1)
        self.assertIn('bad JSON',parsed['semantic_error'])
        with patch('utility_compare.local_llm.generate_json',side_effect=LocalModelError('CUDA unavailable')):
            with self.assertRaisesRegex(LocalModelError,'CUDA'):parse_user_preferences(text,['a','b'],backend='huggingface')

    def test_power_context_is_separate_from_attribute_mass_and_reaches_wording_model(self):
        with tempfile.TemporaryDirectory() as directory,prepare_joint_case(directory,8,4,seed=15) as catalog:
            truth=make_joint_truth(4,seed=991,power_range=(.5,1.5))
            initial=preference_paragraph(truth,catalog.names)
            parsed=parse_user_preferences(initial['text'],initial['schema'])
            learner=JointUtilityLearner(4,(.5,1.5),ensemble_size=2,fit_steps=30,ensemble_steps=3)
            apply_user_preferences(learner,parsed,catalog.names);learner.fit()
            context=JointGraphContext(catalog,initial_preferences=parsed)
            packet=context.packet(learner,[],(0,1),14)
            self.assertIn('estimated_powers',packet)
            self.assertEqual(packet['elicited_power_range'],[.5,1.5])
            for name,value in packet['estimated_attribute_masses'].items():
                self.assertAlmostEqual(value,learner.weights[catalog.names.index(name)])
            with patch('utility_compare.local_llm.generate_json',return_value={'question':'Which complete record do you prefer, T0 or T1?'}) as model:
                question=build_question(packet,0,1,catalog,backend='huggingface',strict=True,allow_wording_fallback=True)
            prompt=model.call_args.args[0]
            self.assertIn('estimated_powers',prompt)
            self.assertIn('validated_initial_preferences',prompt)
            self.assertEqual(question['pair'],[0,1])
            for j,value in enumerate(catalog.X[0]):self.assertIn(repr(float(value)),question['text'])


if __name__=='__main__':unittest.main()
