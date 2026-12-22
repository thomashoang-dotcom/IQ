"""Paper off-grid bounds and an observable-only IOD baseline."""
import inspect
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import warnings
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy import sparse

from utility_compare.continuous_iod import (METHOD,MEMBERSHIP_SCOPE,
    observed_power_grid,simulate_iod_initial_feedback,_validated_feedback,_initial_region,
    grid_scores,offgrid_outer_membership,run_offgrid_iod)
from utility_compare.iod_adapter import load_iod
from utility_compare.iod_lp import SparseCoefficientPolytope


class ContinuousIODTests(unittest.TestCase):
    def test_grid_bound_uses_observed_range_and_contains_offgrid_approximation(self):
        grid,delta,eta=observed_power_grid([.5,1.5],5)
        np.testing.assert_array_equal(grid,[.5,.75,1.,1.25,1.5])
        self.assertEqual(delta,.125)
        self.assertAlmostEqual(eta,.125/(np.e*.5))
        weights=np.array([.6,.3,.1]);powers=np.array([.63,.95,1.37])
        self.assertFalse(np.isin(powers,grid).any())
        nearest=np.abs(grid[None,:]-powers[:,None]).argmin(1)
        theta=np.zeros((3,5));theta[np.arange(3),nearest]=weights
        X=np.r_[np.zeros((1,3)),np.ones((1,3)),np.random.default_rng(81).random((200,3))]
        actual=(X**powers)@weights
        rounded=grid_scores(X,theta.ravel(),grid)
        self.assertLessEqual(float(np.max(abs(actual-rounded))),eta+1e-14)

    def test_rank_and_ratio_answers_keep_rounded_truth_and_use_sparse_constraints(self):
        weights=np.array([.55,.3,.15]);powers=np.array([.63,.95,1.37]);interval=[.5,1.5]
        feedback=simulate_iod_initial_feedback(weights,interval)
        self.assertEqual(feedback['questions_total'],5)
        self.assertNotIn('weights',feedback);self.assertNotIn('powers',feedback)
        grid,_,eta=observed_power_grid(interval,5)
        order,ref,lo,hi=_validated_feedback(feedback,3,np.asarray(interval))
        region=_initial_region(3,5,order,ref,lo,hi,None)
        self.assertTrue(sparse.isspmatrix_csr(region.arrays()[0]))
        theta=np.zeros((3,5));theta[np.arange(3),np.abs(grid[None,:]-powers[:,None]).argmin(1)]=weights
        self.assertTrue(region.contains(theta.ravel()))
        X=np.random.default_rng(4).random((20,3));Phi=(X[:,:,None]**grid).reshape(20,-1)
        actual=(X**powers)@weights
        for a,b in zip(range(10),range(10,20)):
            winner=1 if actual[a]>=actual[b] else -1
            region.add_le(-winner*(Phi[a]-Phi[b]),2*eta)
        self.assertTrue(region.contains(theta.ravel()))

    def test_real_offgrid_oracle_is_callable_only_and_questions_are_accounted(self):
        X=np.random.default_rng(21).random((14,3));weights=np.array([.6,.3,.1]);powers=np.array([.63,.95,1.37])
        values=(X**powers)@weights
        class Oracle:
            def __init__(self):self.calls=[]
            @property
            def theta(self):raise AssertionError('The algorithm may not read the hidden coefficient vector')
            @property
            def powers(self):raise AssertionError('The algorithm may not read the hidden powers')
            def __call__(self,a,b):
                self.calls.append((a,b));return 1 if values[a]>=values[b] else -1
        oracle=Oracle();selector=load_iod(download=False)['select_pair_question']
        with tempfile.TemporaryDirectory() as directory:
            result=run_offgrid_iod(X,simulate_iod_initial_feedback(weights,[.5,1.5]),oracle,
                adaptive_questions=3,pair_pool_size=4,time_limit_seconds=20,
                membership_lp_candidates=8,membership_lp_seconds=3,
                feature_path=Path(directory)/'features.npy')
        self.assertEqual(result['method'],METHOD);self.assertTrue(result['completed'])
        self.assertEqual(result['questions_total'],5+len(oracle.calls))
        self.assertEqual(len(oracle.calls),len(set(oracle.calls)))
        self.assertLessEqual(len(oracle.calls),3)
        self.assertEqual(result['membership_scope'],MEMBERSHIP_SCOPE)
        self.assertFalse(result['exact_membership']);self.assertIsNone(result['powers_estimate'])
        gold=1.05*values>=values.max()-1e-12
        self.assertTrue(np.all(result['selected'][gold]))
        self.assertIs(load_iod(download=False)['select_pair_question'],selector)
        self.assertNotIn('truth',inspect.signature(run_offgrid_iod).parameters)

    def test_pairwise_outer_contains_independent_expanded_joint_membership(self):
        X=np.array([[.1,.85],[.8,.25],[.6,.6],[.95,.1],[.2,.2]])
        grid,_,eta=observed_power_grid([.5,1.5],3);epsilon=.05;c_eta=(2+epsilon)*eta
        Phi=(X[:,:,None]**grid).reshape(len(X),-1)
        feedback=simulate_iod_initial_feedback(np.array([.65,.35]),[.5,1.5])
        args=_validated_feedback(feedback,2,np.array([.5,1.5]))
        region=_initial_region(2,3,*args,None);region.estimate=region.feasible_point()
        result=offgrid_outer_membership(Phi,region,epsilon,c_eta,max_lp_candidates=20,time_limit_seconds=10)
        A,b=region.arrays();joint=[]
        for i in range(len(X)):
            extra=Phi-(1+epsilon)*Phi[i]
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
                r=linprog(np.zeros(region.K),A_ub=sparse.vstack([A,sparse.csr_matrix(extra)]),
                    b_ub=np.r_[b,np.full(len(X),c_eta)],A_eq=np.ones((1,region.K)),b_eq=[1.],
                    bounds=(0.,None),method='highs',options={'threads':1})
            joint.append(r.success)
        self.assertTrue(np.all(result['selected'][np.array(joint)]))

    def test_optimistic_primal_objective_cannot_exclude_a_possible_candidate(self):
        region=SparseCoefficientPolytope(2,1);region.estimate=np.array([1.,0.])
        Phi=np.array([[.4,.8],[.8,.7]])
        fake=SimpleNamespace(success=True,fun=1000.,ineqlin=SimpleNamespace(marginals=np.empty(0)))
        with patch('utility_compare.continuous_iod.linprog',return_value=fake):
            result=offgrid_outer_membership(Phi,region,.05,.1,max_lp_candidates=5,time_limit_seconds=2)
        self.assertTrue(result['selected'][0])

    def test_valid_dual_exclusion_requires_margin_above_expansion(self):
        region=SparseCoefficientPolytope(2,1)
        region.add_le(np.array([-1.,0.]),-.8);region.estimate=np.array([.9,.1])
        Phi=np.array([[.1,.8],[.9,.9]])
        result=offgrid_outer_membership(Phi,region,.05,.1,max_lp_candidates=5,time_limit_seconds=2)
        self.assertFalse(result['selected'][0])
        self.assertEqual(result['statuses'][0],'excluded_offgrid_dual_certificate')
        result_wide=offgrid_outer_membership(Phi,region,.05,1.,max_lp_candidates=5,time_limit_seconds=2)
        self.assertTrue(result_wide['selected'][0])

    def test_zero_interaction_deadline_reports_observed_initial_questions_without_quality(self):
        X=np.array([[.1,.9],[.9,.1]])
        with tempfile.TemporaryDirectory() as directory:
            result=run_offgrid_iod(X,simulate_iod_initial_feedback(np.array([.6,.4]),[.5,1.5]),
                lambda *_:self.fail('No adaptive question should be asked'),time_limit_seconds=0,
                feature_path=Path(directory)/'features.npy')
        self.assertEqual(result['status'],'time_limited_initialization')
        self.assertEqual(result['questions_total'],4)
        self.assertIsNone(result['selected']);self.assertIsNone(result['powers_estimate'])

    def test_invalid_range_or_inconsistent_observed_schema_is_rejected(self):
        for value in [[0,1],[1,1],[1,.5],[.5,np.inf]]:
            with self.subTest(value=value),self.assertRaises(ValueError):observed_power_grid(value)
        feedback=simulate_iod_initial_feedback(np.array([.6,.4]),[.5,1.5])
        feedback['power_range']=[.2,2.]
        with self.assertRaisesRegex(ValueError,'differs'):
            run_offgrid_iod(np.array([[.1,.9],[.9,.1]]),feedback,lambda *_:1,power_range=[.5,1.5])

    def test_invalid_block_size_is_rejected_before_feature_writes_or_feedback(self):
        X=np.array([[.1,.9],[.9,.1]])
        feedback=simulate_iod_initial_feedback(np.array([.6,.4]),[.5,1.5])
        with patch('utility_compare.continuous_iod._build_numeric_features') as build:
            for value in (0,-1,True,np.bool_(True),.5,np.nan,np.inf,None):
                with self.subTest(batch_rows=value),self.assertRaisesRegex(ValueError,'batch_rows is invalid'):
                    run_offgrid_iod(X,feedback,
                        lambda *_:self.fail('Malformed configuration must not consume feedback'),
                        batch_rows=value)
            build.assert_not_called()


if __name__=='__main__':unittest.main()
