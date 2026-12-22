"""An independent test for subboxes certified by the comparisons alone."""
from inference import *
from finish_check import positive,split
from finish_check import ROOT as initial_box
from collections import defaultdict

def inspect(out):
    proof=read(out/'secondary.gz')
    X=old.fixture['X']
    checker=engine.v.Checker(X,engine.v.finish.cover(np.asarray(X)))
    passed=0
    def count(t,box,h):
        if t[0]=='split':
            left,right=split(box,t[1])
            return count(t[2],left,h)+count(t[3],right,h)
        _,pi,lam=t
        if pi!=[[0,1]]:return 0
        # Drop the auxiliary one-unit rival and all pivot contributions.
        # Check every coordinate on the exact subbox with comparison terms only.
        coeff=defaultdict(int)
        for (winner,loser),val in zip(engine.pairlist(h),lam):
            coeff[loser]+=val
            coeff[winner]-=val
        ids=[x for x,v in coeff.items() if v]
        assert ids and len(lam)==len(h) and all(type(z) is int and z>=0 for z in lam)
        for j,(l,r) in enumerate(box):
            positive([coeff[i] for i in ids],[checker.interval(i,j,l) for i in ids],[checker.interval(i,j,r) for i in ids])
        return 1
    for key,item in proof['proofs'].items():
        if item['result'][0]!='e':continue
        tag,method,x,k=key.split('_')
        hist=read(out/'proofs'/(tag+'.gz'))['history']
        h=hist if method=='observed' else hist[:int(k)]+hist[int(k)+1:]
        passed+=count(item['result'][1],initial_box,h)
    print('Comparison-only subbox contradictions checked in secondary certificates',passed,flush=True)
    return passed
if __name__=='__main__':inspect(HERE/'measured')
