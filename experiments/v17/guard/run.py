"""Interface regressions, threshold audit and independent reclassification of fixed NYC 2023 histories."""
from pathlib import Path
import sys,json,gzip,csv,statistics,hashlib,argparse,tempfile,os
from collections import defaultdict
from fractions import Fraction
from itertools import product
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
sys.path.insert(0,str(EXP/'v16/core'))
import certified as c
from certified import np,consistency as ck
def read(f):return json.loads(f.read_bytes())
def write(f,rows,make):
    if make:
        with f.with_suffix('.tmp').open('w',newline='') as stream:
            wr=csv.DictWriter(stream,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
        f.with_suffix('.tmp').replace(f)
    else:assert list(csv.DictReader(f.open()))==[{k:str(t) for k,t in r.items()} for r in rows],f
def regress():
    X=np.array([[1.,0.],[0.,1.],[.5,.5],[.75,.75]])
    base=c.filter_catalog(X,[])[0]
    assert base.tolist()==[True,True,False,True]
    cyc=[(0,1,'strict'),(1,2,'weak'),(2,0,'weak')]
    for Y,ev,proof in [
        (X,cyc,'strict-cycle'),(X,[(0,1,'strict'),(1,0,'tie')],'strict-cycle'),
        (X,[(2,3,'strict')],'monotonicity'),(X,[(2,3,'weak')],'dual'),
        (np.array([[.01,.01],[1.,0.],[0.,1.]]),[(0,1,'weak'),(0,2,'weak')],'dual')]:
        current,rec=c.filter_catalog(Y,ev)
        assert rec['consistency'][1]==proof and rec['action']=='range-only'
        assert np.array_equal(current,c.filter_catalog(Y,[])[0]) and np.array_equal(current,c.filter_catalog(Y,ev,rec)[0])
        assert not c.filter_catalog(Y,ev,hypothetical=True)[0].any()
    assert c.filter_catalog(X,cyc,trusted=False)[0].all()
    ev=[(0,1,'tie'),(1,2,'weak'),(2,0,'weak')]
    assert c.filter_catalog(X,ev)[1]['status']=='compatible'
    assert c.filter_catalog(X,[(0,1,'near'),(1,2,'abstain')])[1]['turns']==3
    with patch.object(c.v,'lp',side_effect=RuntimeError('failed proposal')):
        for hyp in (False,True):
            mask,rec=c.filter_catalog(X,[(0,1,'weak')],hypothetical=hyp)
            assert rec['status']=='undecided' and np.all(mask[base]) and rec['action']=='range-only'
    # Enumerate the six directed edges of a 3-vertex graph. A weak order is
    # realizable iff one of the 3^3 integer assignments satisfies every edge.
    edges=[(i,j) for i in range(3) for j in range(3) if i!=j]
    bad=0
    for labels in product(range(3),repeat=6):
        events=[(a,b,'strict' if k==2 else 'weak') for (a,b),k in zip(edges,labels) if k]
        feasible=any(all(w[a]>=w[b]+int(op=='strict') for a,b,op in events) for w in product(range(3),repeat=3))
        assert ck.strict_cycle(c.parse(events,3))!=feasible
        bad+=not feasible
    print('729 directed graphs checked,',bad,'strict conflicts. Cycle, model, unknown and trust tests passed.')
def thresholds():
    old=EXP/'v14'
    X=np.array(read(old/'nyc/proof/catalog.json')['X'])
    for k,r in read(old/'nyc/evaluation.json').items():
        y=(X**r['powers'])@np.asarray(r['weights'])
        assert set(np.where(y.max()-1.05*y<=1e-12)[0])==set(r['targets'])
        yield 'nyc24',k,y
    with np.load(old/'batch/data/evaluator_only.npz') as f:
        for k in sorted(f.files):yield 'rental_control',k,f[k]
    for p in sorted((old/'acquisition/fixtures').glob('*.npz')):
        with np.load(p) as f:yield 'acquisition',p.stem,f['scores']
    for r in read(EXP/'transfer/interviews.json'):
        if r['arm']=='entropy':yield 'nyc23_original',r['id'],np.array(r['scores'])
    for r in read(EXP/'v16/robust/measured/profiles.json'):yield 'nyc23_new',r['id'],np.array(r['scores'])
def audit_scores():
    rows=[]
    for group,key,Y in thresholds():
        assert Y.ndim==1 and np.isfinite(Y).all() and np.all(Y>=0)
        M=float(max(Y))
        # Compare 21*y >= 20*max exactly for the recorded/reconstructed floats.
        a,b=M.as_integer_ratio()
        num=[float(y).as_integer_ratio() for y in Y]
        T={i for i,(p,q) in enumerate(num) if 21*p*b>=20*q*a}
        ordinary=set(np.flatnonzero(1.05*Y>=M).tolist())
        tol=set(np.flatnonzero(1.05*Y>=M-1e-12).tolist())
        assert tol==set(np.flatnonzero(M-1.05*Y<=1e-12).tolist())
        rows.append(dict(study=group,key=key,rows=len(Y),exact=len(T),floating=len(ordinary),evaluator=len(tol),
                    changed=len(tol^T),rounded_changes=len(T^ordinary),tolerance_changes=len(tol^ordinary),
                    changed_ids=' '.join(map(str,sorted(tol^T))),min_abs_gap=float(abs(M-1.05*Y).min())))
    print('Cutoff audit',len(rows),'profiles',sum(i['rows'] for i in rows),'rows,',sum(i['changed'] for i in rows),'changed labels')
    return rows
def digest(h):return hashlib.sha256(json.dumps(h).encode()).hexdigest()
def classify(out,make):
    data=[r for r in read(EXP/'transfer/interviews.json') if r['arm']=='entropy']+read(EXP/'v16/robust/measured/profiles.json')
    X=np.array(read(EXP/'transfer/fixture.json')['X'])
    folder=EXP/'v16/refined/measured'
    path=out/'contradictions.json'
    proofs={} if make else read(path)
    memo={};summ=[];remaining=0
    for r in data:
        H=[x.copy() for x in r['history']];H[-1][-1]*=-1
        old=set();upper=set();seen=set()
        for q in range(-1,14):
            h=[x.copy() for x in H]
            if q>=0:h[q][-1]*=-1
            u=digest(h)
            if u not in memo:
                cuts=[(i,j) if a==1 else (j,i) for i,j,a in h]
                if make:
                    lam=ck.propose_dual(X,cuts,c.v)
                    if lam: proofs[u]=dict(history=h,integer_multipliers=lam)
                if u in proofs:
                    assert proofs[u]['history']==h and ck.valid_dual(X,cuts,proofs[u]['integer_multipliers'],c.v,True)
                o=json.loads(gzip.decompress((folder/'proofs'/(u+'.gz')).read_bytes()))
                live=set(o['kept']);w=set(o['seen'])
                assert w<=live and (u not in proofs or not w)
                memo[u]=live,w
                remaining+=int(u not in proofs and live!=w)
            live,w=memo[u]
            old|=live;seen|=w
            if u not in proofs:upper|=live
        Y=np.array(r['scores']);T=set(np.flatnonzero(1.05*Y>=max(Y)-1e-12))
        assert T<=seen==upper<=old
        def alpha(S):return max([0.]+[float(max(Y)-1.05*Y[i]) for i in S-T])
        summ.append(dict(dataset='NYC2023',cohort='new' if 'w' in r else 'original',truth=r['truth'],buyer=r['id'],turns=15,
                     history=digest(H),exact_old=int(old==seen),old=len(old),after=len(upper),targets=len(T),misses=0,joint=1,
                     precision=len(T)/len(upper),recall=1,alpha_old=alpha(old),alpha_new=alpha(upper),
                     final_ids=' '.join(map(str,sorted(upper)))))
    if make:
        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(proofs,sort_keys=True));tmp.replace(path)
    assert set(proofs)<=set(memo)
    print('Dual exclusions',len(proofs),'of',len(memo),'surviving branches with unknown rows',remaining,'exact unions',len(summ))
    write(out/'unions.csv',summ,make)
    groups=[]
    for cohort,truth in product(['original','new'],['linear','nonlinear']):
        g=[r for r in summ if r['cohort']==cohort and r['truth']==truth]
        dif=[r['alpha_new']-r['alpha_old'] for r in g]
        groups.append(dict(dataset='NYC2023',cohort=cohort,truth=truth,eligible=len(g),joint=len(dif),
               before_exact=sum(r['exact_old'] for r in g),after_exact=len(g),
               **{s:statistics.mean(r[s] for r in g) for s in ('old','after','alpha_old','alpha_new')},
               lower=sum(x< -1e-12 for x in dif),tied=sum(abs(x)<=1e-12 for x in dif),higher=sum(x>1e-12 for x in dif)))
    write(out/'summary.csv',groups,make)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--run',action='store_true');g.add_argument('--verify',action='store_true')
    ap.add_argument('--out',type=Path);a=ap.parse_args()
    if a.run and not a.out:ap.error('Choose a separate output directory')
    dest=a.out or HERE/'measured'
    if a.run:dest.mkdir(exist_ok=True,parents=True)
    regress();write(dest/'threshold.csv',audit_scores(),a.run);classify(dest,a.run)
