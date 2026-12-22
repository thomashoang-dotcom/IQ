"""Functional and replay checks for the v20 bounded API."""
import copy
import json
import unittest
from unittest.mock import patch
from collect20 import (fixture, MODES, np, ordinary, ROOT, read, reorder)
from iq20 import filter_catalog, protect_catalog


class StableTests(unittest.TestCase):
    def test_joint_layout_and_profile(self):
        X,h=fixture()
        for fn in MODES.values():
            m,r=fn(X,h,trusted=True)
            self.assertEqual(r['turns'],8)
            rows=[9,1,4,6,7,0,2,3,8,5]
            y,h2=reorder(X,h,rows,[3,0,2,1,4])
            u,q=fn(y,h2,trusted=True)
            self.assertTrue(np.array_equal(m[rows],u))
            self.assertEqual(q['canonical'],r['canonical'])
            self.assertTrue(np.array_equal(fn(y,h2,json.loads(json.dumps(q)),trusted=True)[0],u))
            for k,profile in enumerate(q['profiles']):
                if not profile:continue
                spec=ordinary.old.parse(h2 if fn==filter_catalog else h2[:k]+h2[k+1:],len(y))
                self.assertTrue(ordinary.check_profile(y,spec,profile['powers_twice'],
                                                       profile['weight_masses'],(.5,1.5)))
            with self.assertRaises(ValueError):fn(y,h2,r,trusted=True)
            altered=copy.deepcopy(q)
            altered['retained'].pop()
            with self.assertRaises(ValueError):fn(y,h2,altered,trusted=True)

    def test_duplicate_rows_columns_and_zero(self):
        x=np.array([[0.,0.,1.],[.1,.1,.6],[-0.,0.,1.],[1.,1.,0.]])
        h=[(2,3,'weak'),(1,0,'abstain')]
        for fn in MODES.values():
            mask,p=fn(x,h,trusted=True)
            self.assertEqual(mask[0],mask[2])
            y,g=reorder(x,h,[3,1,0,2],[2,0,1])
            u,q=fn(y,g,trusted=True)
            self.assertEqual(p['canonical'],q['canonical'])
            self.assertTrue(np.array_equal(mask[[3,1,0,2]],u))
            self.assertTrue(fn(np.zeros((3,2)),[],trusted=True)[0].all())

    def test_ambiguous_signature_retains_all(self):
        x=np.array([[1.,0.],[0.,1.],[.01,.01],[1.,1.]])
        for fn in MODES.values():
            mask,p=fn(x,[],trusted=True)
            self.assertEqual(p['reason'],'ambiguous-column-signatures')
            self.assertTrue(mask.all())
            self.assertTrue(fn(x,[],p,trusted=True)[0].all())

    def test_arithmetic_failure_retains_all(self):
        X,h=fixture()
        for fn in MODES.values():
            with patch.object(ordinary.old,'classify',side_effect=ArithmeticError('stopped')):
                m,p=fn(X,h,trusted=True)
            self.assertTrue(m.all())
            self.assertEqual(p['reason'],'arithmetic-fallback')
            self.assertTrue(fn(X,h,p,trusted=True)[0].all())

    def test_small_denominators(self):
        src=read(ROOT/'v19/transfer/example.json')
        h=[(a,b,'weak') for a,b in src['answers']]
        for value in [0.,2.**-96,2.**-97,1e-15,2.**-1074]:
            X=np.array(src['X'],dtype=np.float64)
            X[-1]=value
            for fn in MODES.values():
                mask,r=fn(X,h,trusted=True)
                self.assertTrue(mask[4])
                self.assertFalse(mask[-1])
                self.assertTrue(np.array_equal(mask,fn(X,h,r,trusted=True)[0]))

    def test_normalization_and_origin(self):
        x=np.array([[1.],[.94]])
        y=.5*x+.5
        h=[(0,1,'weak')]
        old=[dict(source='price',zero=0,one=100,direction='benefit',revision='2024')]
        new=[dict(source='price',zero=-100,one=100,direction='benefit',revision='2024')]
        for fn in MODES.values():
            _,r=fn(x,h,trusted=True,normalization=old)
            with self.assertRaises(ValueError):fn(y,h,r,trusted=True,normalization=old)
            with self.assertRaises(ValueError):fn(x,h,r,trusted=True,normalization=new)
            with self.assertRaises(ValueError):fn(x,h,r,trusted=True,normalization=old,interval=(1,1.5))
            with self.assertRaises(ValueError):fn(x,h,r,trusted=True)
            with self.assertRaises(ValueError):fn(x,h,trusted=True,normalization=[])
            self.assertTrue(fn(y,h,trusted=True,normalization=new)[0][1])
        self.assertTrue(x[0,0]>x[1,0] and y[0,0]>y[1,0])
        self.assertLess(21*x[1,0],20*x[0,0])
        self.assertGreater(21*y[1,0],20*y[0,0])

    def test_charged_turns_and_trust(self):
        X,h=fixture()
        for fn in MODES.values():
            self.assertTrue(fn(X,h)[0].all())
            self.assertTrue(fn(X,h,trusted=True,interval=None)[0].all())
            _,p=fn(X,[(1,2,'near'),(0,1,'abstain')]*7,trusted=True)
            self.assertEqual(p['turns'],15)
            with self.assertRaises(ValueError):fn(X,h*3,trusted=True)
            with self.assertRaises(ValueError):fn(X,[(True,2,'weak')],trusted=True)
            with self.assertRaises(ValueError):fn(X,h,trusted=1)
        with self.assertRaises(ValueError):protect_catalog(X,[(0,1,'strict')],trusted=True)
        _,p=filter_catalog(X,[(0,1,'strict')]+h,trusted=True)
        self.assertEqual(p['reason'],'strict-cycle')


if __name__=='__main__':
    unittest.main()
