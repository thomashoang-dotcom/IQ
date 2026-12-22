"""Adaptive alternate-buyer search adapted from the supplied v18 referee diagnostics.
A failed proposal gives no conclusion. The interval test is the admission rule."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import collections,csv,json,sys,math,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

if not __debug__: raise RuntimeError('Enable assertions')
E=Path(__file__).resolve().parents[2]
C=E/'v18/close/measured'
X=np.asarray(json.loads((E/'transfer/fixture.json').read_text())['X'])
assert X.shape==(128,4) and X.min()>=0 and X.max()<=1

def read(name):
    with (C/name).open() as stream:yield from csv.DictReader(stream)
def key(r):return int(r['index']),r['arm']
def ids(r):return set(map(int,r['ids'].split()))
H=collections.defaultdict(list)
for r in read('questions.csv'):
    if r['condition']=='flip':H[key(r)].append(r)
cases={(key(r),r['output']):r for r in read('cases.csv') if r['condition']=='flip' and r['segment']=='trigger'}
assert len(cases)==178
Q=2**96
def floor_value(x,p):
    # Exact integer bounds for p in {1/2,1,3/2} on binary64 inputs.
    a,b=float(x).as_integer_ratio()
    m=int(2*p)
    return math.isqrt(Q**2*a**m//b**m)
def interval_scores(p,mass):
    lower=[sum(w*floor_value(xi,pi) for xi,pi,w in zip(row,p,mass)) for row in X]
    return lower,[v+sum(mass) for v in lower]
def verify(questions,p,mass):
    assert len(questions)==14 and len(p)==len(mass)==4
    assert all(z in (0.5,1,1.5) for z in p)
    assert all(type(z) is int and z>=0 for z in mass) and sum(mass)>0
    lo,hi=interval_scores(p,mass)
    first=None
    for j,q in enumerate(questions,1):
        winner,loser=int(q['a']),int(q['b'])
        z=int(q['truthful'])
        if z==-1:winner,loser=loser,winner
        assert lo[winner]>hi[loser]
        if first is None:
            if 21*lo[loser]>20*hi[winner]:first=j
            else:assert 21*hi[loser]<20*lo[winner]
        assert int(q['recorded'])==(-z if j==first else z)
        assert int(q['opportunity'])==int(j==first)
    assert first
    best=max(lo); cap=max(hi)
    targets={i for i,y in enumerate(lo) if 21*y>20*cap}
    assert all(i in targets or 21*y<20*best for i,y in enumerate(hi))
    best_ids={i for i,y in enumerate(hi) if y>=best}
    if len(best_ids)!=1:return targets,None
    return targets,best_ids.pop()
def propose(questions,p,missing,obs,prot):
    Z=X**np.asarray(p)
    A=[]; occurred=False
    for q in questions:
        win,lose=int(q['a']),int(q['b'])
        if q['truthful']=='-1':win,lose=lose,win
        if q['opportunity']=='1':
            A.append(1.05*Z[lose]-Z[win])
            occurred=True
        A.append(Z[win]-(1 if occurred else 1.05)*Z[lose])
    for i in missing:
        G=np.vstack([A,1.05*Z[i]-Z])
        sol=linprog([0.]*4+[-1.],A_ub=np.c_[-G,np.ones(len(G))],b_ub=np.zeros(len(G)),
                A_eq=[[1.]*4+[0.]],b_eq=[1.],bounds=(0,None),method='highs')
        if not sol.success or sol.x[-1]<1e-7:continue
        mass=[int(round(2**40*w)) for w in sol.x[:4]]
        # Move away from accidental near-equality at the evaluation threshold.
        # This adjustment precedes all exact checks.
        y=Z@np.array(mass)/sum(mass)
        if min(abs(1.05*y-max(y)))<1e-10:
            mass[0]+=131071
        T,best=verify(questions,p,mass)
        y=Z@np.array(mass)/sum(mass)
        assert min(abs(1.05*y-max(y)))>1e-12
        if best is None:continue
        assert i in T and T<=prot
        yield dict(powers=p,mass=mass,true_targets=sorted(T),missed=sorted(T-obs),favorite=best,lost_favorite=best not in obs)
def measure(powers):
    profiles=[]
    for (k,output),r in cases.items():
        if output!='observed':continue
        b=cases[k,'protected']
        assert r['exact']==b['exact']=='1' and r['fallback']=='0'
        assert r['turns']==b['turns']=='15'
        obs,prot=ids(r),ids(b)
        assert obs<=prot
        proposals=[]
        for p in powers:
            proposals.extend(propose(H[k],p,sorted(prot-obs),obs,prot))
            if proposals:break
        if proposals:
            v=max(proposals,key=lambda x:(x['lost_favorite'],len(x['missed'])/len(x['true_targets'])))
            profiles.append(dict(index=k[0],arm=k[1],original_truth=r['truth'],history=r['history'],first=int(r['opportunity']),**v))
    print('Affected selector sessions',len(profiles),'/ 89. Distinct signed histories',len({r['history'] for r in profiles}),'/ 75')
    print(collections.Counter(r['arm'] for r in profiles))
    if profiles:print('Example',max(profiles,key=lambda x:(x['lost_favorite'],len(x['missed'])/len(x['true_targets']))))
    return profiles

def generate(out):
    # Ordered as in the diagnostic, dropping duplicate corner vectors.
    powers=list(dict.fromkeys([(1,)*4,(.5,)*4,(1.5,)*4]+list(itertools.product((.5,1.5),repeat=4))))
    profiles=measure(powers)
    out.write_text(json.dumps(profiles,indent=2)+'\n')
    return profiles

if __name__=='__main__':
    generate(Path(sys.argv[1]))
