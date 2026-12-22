"""Contract tests. See README.md for a test command."""
from pathlib import Path
from unittest.mock import patch
import itertools
import json
import random
import subprocess
import sys
import tempfile
import unittest
import solve as s

HERE=Path(__file__).resolve().parent

def sample():
    return json.loads((HERE/'example.json').read_bytes())

def fourier_motzkin(constraints):
    """Independent feasibility oracle for test matrices with integer rows.

    Substitute w4=1-w1-w2-w3 then eliminate the remaining variables using
    all pairs of opposing bounds. The final entry is the constant term.
    """
    A={(a-d,b-d,c-d,d) for a,b,c,d in constraints}
    for _ in range(3):
        positive=[u for u in A if u[0]>0]
        negative=[u for u in A if u[0]<0]
        B={u[1:] for u in A if not u[0]}
        for u in positive:
            for v in negative:
                B.add(tuple(u[0]*b-v[0]*a for a,b in zip(u[1:],v[1:])))
        A=B
        if any(not any(v[:-1]) and v[-1]<0 for v in A):
            return False
    return True

def reference(X,H):
    sign=[tuple(i-j for i,j in zip(X[w],X[l])) for w,l in H]
    nonnegative=[tuple(int(i==j) for j in range(4)) for i in range(4)]
    for i,y in enumerate(X):
        target=[tuple(21*a-20*b for a,b in zip(y,r)) for r in X]
        if any(fourier_motzkin(nonnegative+target+sign[:k]+sign[k+1:]) for k in range(len(H))):
            yield i

class Contract(unittest.TestCase):
    def test_binary_independent_oracle(self):
        rng=random.Random(1997)
        for _ in range(24):
            X=[[rng.randrange(2) for _ in range(4)] for _ in range(6)]
            H=[list(z) for z in rng.sample(list(itertools.combinations(range(6),2)),4)]
            for edge in H:
                if rng.getrandbits(1): edge.reverse()
            data=dict(sample(),X=X,answers=H)
            expected=list(reference(X,H))
            result,_=s.checked(data)
            self.assertEqual(result['witnessed'],expected)
            self.assertEqual(result['status'],'exact' if expected else 'conflict_fallback')
            self.assertEqual(result['retained'],expected or list(range(6)))

    def test_malformed_contract(self):
        for value in (float('nan'),float('inf'),-1.,1.1,True):
            data=sample()
            data['X'][0][0]=value
            with self.assertRaises(ValueError):
                s.checked(data)
        for answers in ([[0,1],[1,0]],[[0,1],[2,2]],[[0,6],[0,2]],
                        list(map(list,itertools.combinations(range(6),2)))):
            with self.assertRaises(ValueError):
                s.checked(dict(sample(),answers=answers))

    def test_no_exclusions_on_failure(self):
        data=sample()
        for stage in ('solver','replay'):
            with patch.object(s.kernel,stage,side_effect=ArithmeticError):
                result,r=s.checked(data)
            self.assertEqual(result['status'],'arithmetic_fallback')
            self.assertEqual(result['unresolved'],list(range(6)))
            self.assertEqual(result,s.replay(data,r))
        for key,metadata in [('untrusted',dict(trusted=False)),
                             ('insufficient_comparisons',dict(answers=[[0,1]]))]:
            result,r=s.checked(dict(data,**metadata))
            self.assertEqual(result['status'],key)
            self.assertEqual(result['retained'],list(range(6)))
            self.assertFalse(result['witnessed'])

    def test_bindings_restored(self):
        old=s.m.g.power_bounds
        with self.assertRaises(ArithmeticError):
            with s.use_enclosures():
                self.assertIs(s.m.g.power_bounds,s.power_bounds)
                raise ArithmeticError
        self.assertIs(s.m.g.power_bounds,old)

    def test_replay_rejects_changed_inputs_and_witness(self):
        d=sample()
        d['X'][-1]=[0.]*4
        result,record=s.checked(d)
        self.assertEqual(result['status'],'exact')
        self.assertEqual(record['method'],'binary')
        d['X'][-1][0]=1e-15
        with self.assertRaises(AssertionError):s.replay(d,record)
        d['X'][-1][0]=0.
        record['witnesses'][0]=[0]*4
        with self.assertRaises(AssertionError):s.replay(d,record)

    def test_cli_boundary(self):
        with tempfile.TemporaryDirectory() as work:
            q=Path(work)/'q.json'
            proof=Path(work)/'p.gz'
            data=sample()
            data['X'][-1]=[2.**-1074]*4
            q.write_text(json.dumps(data))
            cmd=[sys.executable,'-B',str(HERE/'solve.py'),str(q)]
            fresh=json.loads(subprocess.check_output(cmd+['--write-proof',str(proof)]))
            self.assertEqual(fresh['retained'],[0,1,2,3,4])
            self.assertEqual(fresh['status'],'exact')
            restored=json.loads(subprocess.check_output(cmd+['--replay',str(proof)]))
            self.assertEqual(fresh,restored)
            q.write_text(json.dumps(sample()))
            failure=subprocess.run(cmd+['--replay',str(proof)],capture_output=True)
            self.assertNotEqual(failure.returncode,0)
            self.assertEqual(json.loads(failure.stdout)['unresolved'],list(range(6)))

if __name__=='__main__':
    unittest.main()
