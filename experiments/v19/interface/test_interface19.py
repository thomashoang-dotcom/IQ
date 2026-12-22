"""Small live and replay checks. Run from this folder with python -B test_interface19.py."""
import copy,json,unittest
from unittest.mock import patch
from permutations19 import fixture
from iq19 import np,filter_catalog,protect_catalog,ordinary
from collect19 import CAT,read,sessions,HERE


class CanonicalInterface(unittest.TestCase):
    def setUp(self):
        self.X,self.h=fixture()

    def test_canonical_five_attributes(self):
        for order in ((0,1,2,3,4),(2,3,4,1,0),(3,2,0,4,1)):
            A=self.X[:,order].copy()
            mask,r=filter_catalog(A,self.h,trusted=True)
            self.assertEqual(r['retained'],[9])
            self.assertEqual(r['turns'],8)
            self.assertEqual(r['reason'],'nonlinear')
            profile=r['profiles'][0]
            spec=ordinary.old.parse(self.h,len(A))
            self.assertTrue(ordinary.check_profile(A,spec,profile['powers_twice'],
                                                   profile['weight_masses'],(.5,1.5)))
            restored=filter_catalog(A,self.h,json.loads(json.dumps(r)),trusted=True)
            self.assertTrue(np.array_equal(mask,restored[0]))
            with self.assertRaises(ValueError):
                filter_catalog(A[:,::-1],self.h,r,trusted=True)
            guard,proof=protect_catalog(A,self.h,trusted=True)
            replay,_=protect_catalog(A,self.h,json.loads(json.dumps(proof)),trusted=True)
            self.assertTrue(np.array_equal(guard,replay))
            self.assertTrue(guard[9])
            self.assertEqual(len(proof['canonical']['branches']),7)
            for k,profile in enumerate(proof['profiles']):
                if profile:
                    spec=ordinary.old.parse(self.h[:k]+self.h[k+1:],len(A))
                    self.assertTrue(ordinary.check_profile(A,spec,profile['powers_twice'],
                                                        profile['weight_masses'],(.5,1.5)))
            if order==(0,1,2,3,4):
                before=guard
            else:
                self.assertTrue(np.array_equal(guard,before))

    def test_untrusted_and_failed_proposals(self):
        for solve in (filter_catalog,protect_catalog):
            self.assertTrue(solve(self.X,self.h)[0].all())
            for box in (None,(0,1),(1,1),(.1,.5),(1,2),(.5,),('x',1)):
                self.assertTrue(solve(self.X,self.h,trusted=True,interval=box)[0].all())
            with self.assertRaises(ValueError):
                solve(self.X,self.h*3,trusted=True)
            with self.assertRaises(ValueError):
                solve(self.X,[(0,1,'weak')],trusted=1)
        with patch.object(ordinary.v,'lp',side_effect=RuntimeError('failed proposal')):
            mask,proof=filter_catalog(self.X,self.h,trusted=True)
            self.assertEqual(proof['reason'],'feasibility-unresolved')
            self.assertTrue(mask[9])
        with patch.object(ordinary.v,'verify',side_effect=RuntimeError('failed proof')):
            mask,proof=filter_catalog(self.X,self.h,trusted=True)
            self.assertEqual(proof['reason'],'exclusion-search-failed')
            self.assertTrue(mask[9])

    def test_boundaries(self):
        x=np.array([[1.,0.],[0.,1.],[.25,0.],[0.,9/64],[1.,1.]])
        h=[(0,1,'weak'),(3,2,'weak')]
        for i,expected in enumerate([[0,1,4],[0,4],[4]]):
            _,info=filter_catalog(x,h[:i],trusted=True)
            self.assertEqual(info['retained'],expected)
        _,r=filter_catalog(x,[(0,1,'strict'),(1,0,'weak')],trusted=True)
        self.assertEqual(r['action'],'range-only')
        self.assertEqual(r['reason'],'strict-cycle')
        with self.assertRaises(ValueError):protect_catalog(x,[(0,1,'tie')],trusted=True)
        _,r=protect_catalog(x,[(1,0,'near'),(0,1,'abstain')],trusted=True)
        self.assertEqual(r['turns'],3)
        self.assertFalse(r['profiles'])
        _,r=protect_catalog(x,[(2,4,'weak'),(3,4,'weak')],trusted=True)
        self.assertEqual(r['reason'],'conflict-beyond-budget')
        self.assertEqual(r['retained'],[0,1,4])

    def test_replay_identity(self):
        X,H=self.X,self.h
        _,r=filter_catalog(X,H,trusted=True)
        changed=copy.deepcopy(r)
        changed['profiles'][0]['powers_twice'][0]=99
        with self.assertRaises(ValueError):filter_catalog(X,H,changed,trusted=True)
        with self.assertRaises(ValueError):filter_catalog(X,H,r,trusted=True,interval=(.5,1.))
        with self.assertRaises(ValueError):filter_catalog(X,H[::-1],r,trusted=True)
        with self.assertRaises(ValueError):filter_catalog(X,H,r)
        with self.assertRaises(ValueError):protect_catalog(X,H,r,trusted=True)

    def test_identical_columns_and_rows(self):
        X=np.array([[.2,.2,.8],[.2,.2,.8],[.4,.4,.7],[.1,.1,.95]])
        H=[(0,1,'tie'),(3,2,'weak')]
        m,r=filter_catalog(X,H,trusted=True)
        u,z=filter_catalog(X[:,::-1],H,trusted=True)
        self.assertEqual(m[0],m[1])
        self.assertTrue(np.array_equal(m,u))
        self.assertEqual(z['canonical'],r['canonical'])
        self.assertTrue(filter_catalog(np.zeros((3,2)),[],trusted=True)[0].all())


if __name__=='__main__':
    unittest.main()
