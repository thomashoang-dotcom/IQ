"""Independent constructive lower bound on possible membership. No held-out data."""
from batch import ns, data, classify, lp, np, weak, save, load, write, hashmask, Path, json, os, v
from math import isqrt
import argparse


def search(X,history):
    i,j=np.asarray(weak(history,len(X))).T
    assert len(i)==len(history)==14
    profiles=[]
    d=X.shape[1]
    start=ns()
    for p in (1,2,3):
        Z=X**(p/2)
        A=Z[j]-Z[i]
        res=lp(np.r_[np.zeros(d),-1.],A_ub=np.c_[A,np.ones(len(i))],b_ub=np.zeros(len(i)),
              A_eq=np.r_[np.ones(d),0][None,:],b_eq=[1.],bounds=[(0,None)]*(d+1))
        if not res.success or res.x[-1]<1e-8:continue
        weights=[res.x[:-1]]
        for direction in np.eye(d):
            trial=lp(-direction,A_ub=A,b_ub=np.full(len(i),-res.x[-1]/2),
                     A_eq=np.ones((1,d)),b_eq=[1.],bounds=[(0,None)]*d)
            if trial.success:weights.append(trial.x)
        for w in weights:
            w=np.maximum(0,w)
            w=np.floor(w/w.sum()*2**24).astype(int)
            if 0<int(sum(w))<=2**24+1:profiles.append([p,w.tolist()])
    return profiles,ns()-start


def lower(X,history,profiles):
    i,j=np.asarray(weak(history,len(X))).T
    assert len(i)==len(history)==14
    result=np.zeros(len(X),dtype=bool)
    good=[]; bounds={}
    for p,w in profiles:
        assert p in (1,2,3) and all(type(a) is int and a>=0 for a in w) and 0<sum(w)<=2**24+1
        if p not in bounds:
            def exact_lower(x):
                a,b=float(x).as_integer_ratio()
                return isqrt((a**p<<64)//b**p)
            bounds[p]=np.fromiter(map(exact_lower,X.flat),dtype=np.int64).reshape(X.shape)
        lo=bounds[p]@np.array(w,dtype=np.int64);hi=lo+sum(w)
        if np.all(lo[i]>hi[j]):
            result|=(21*lo>20*hi.max())
            good.append([p,w])
    return result,good


def run(dest,smoke=False):
    roster,matrices=data()
    if smoke:roster=roster[:2]
    out=[]; all_proofs={}
    for o in roster:
        X=matrices[o['matrix']]
        trial,elapsed=search(X,o['history'])
        t=ns()
        keep,proofs=lower(X,o['history'],trial)
        verify=ns()-t
        all_proofs[o['case_id']]=proofs
        out.append(dict(case_id=o['case_id'],n=o['n'],proposed=len(trial),checked=len(proofs),
                        witnessed=int(keep.sum()),search_ns=elapsed,verification_ns=verify,mask_hash=hashmask(keep)))
    write(dest/'witnesses.csv',out)
    save(dest/'witnesses.gz',all_proofs)
    print('Total witness occurrences',sum(r['witnessed'] for r in out),'across',len(out),'fixed interviews.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--cpu',type=int)
    args=p.parse_args()
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{args.cpu if args.cpu is not None else min(os.sched_getaffinity(0))})
    run(args.dest,args.smoke)
