"""Close gaps left by the continuous NYC certificate search.

Pass --data with the folder produced by search.py and --output with a new
folder for the additional ledger. The default folders are results and finish.
"""
from search import simplex, clock, csv_save, write, np, scipy, linprog
from scipy.optimize import minimize
from finish_check import (inputs, pairs, readbox, Checker, Q, ROOT, HERE, split, verify)
from collections import Counter
from pathlib import Path
import argparse, json, hashlib, platform, resource, sys

def cover(X):
    q=int(X.min(1).argmax())
    above=np.flatnonzero((X>X[q]).any(1)).tolist()+[q]
    return [i for i in above if not ((X[above]>=X[i]).all(1)&(X[above]>X[i]).any(1)).any()]

class Finish:
    def __init__(self,X,check,hist):
        self.check=check
        self.choices=pairs(hist)
        self.X=X
        self.r=X[check.cover]
        self.u,self.v=[X[list(ids)] for ids in zip(*self.choices)]
        self.stats=Counter()
    def relax(self,x,box):
        n=len(self.r)
        t=clock()
        lo,hi=np.array(box,dtype=float).T/Q+.5
        g=np.linspace(lo,hi,17)
        def atoms(U):
            return (U[:,None,:]**g).reshape(len(U),-1).T
        # Each rival and observed pair contributes one column.
        D=np.c_[1.05*atoms(self.X[[x]])-atoms(self.r), atoms(self.u)-atoms(self.v)]
        sol=simplex(-D)
        self.stats['box_lp_s']+=clock()-t
        self.stats['boxes']+=1
        if not sol.success: return None,None
        if sol.fun < -1e-9:
            masses=np.rint(sol.x[:-1]*1e12).astype(np.int64).tolist()
            pi=[[i,v] for i,v in zip(self.check.cover,masses) if v]
            lam=masses[n:]
            t=clock()
            try:
                count=self.check.leaf(x,self.choices,box,pi,lam)
            except AssertionError:pass
            else:
                self.stats['intervals']+=count
                return ['leaf',pi,lam],None
            finally:
                self.stats['leaf_check_s']+=clock()-t
        mass=-sol.ineqlin.marginals.reshape(len(g),4)
        mean=(g*mass).sum(0)/np.maximum(mass.sum(0),1e-15)
        variance=(((g-mean)**2)*mass).sum(0)
        # Branch on the coordinate where the relaxed distribution mixes powers.
        j=int(variance.argmax()) if variance.max()>1e-14 else int((hi-lo).argmax())
        if box[j][1]-box[j][0]<2:
            j=int((hi-lo).argmax())
        return None,j
    def branch(self,x,box=ROOT,depth=0):
        if self.stats['boxes']>=3000: return None
        self.stats['depth']=max(self.stats['depth'],depth)
        proof,j=self.relax(x,box)
        if proof:return proof
        if j is None or box[j][1]-box[j][0]<2:return None
        a,b=split(box,j)
        left=self.branch(x,a,depth+1)
        if left is None:return None
        right=self.branch(x,b,depth+1)
        if right is None:return None
        return ['split',j,left,right]

    def witness(self,x):
        """Search with continuous proposals and re-fit w after dyadic snapping."""
        def matrix(p):
            return np.vstack([1.05*self.X[x]**p-self.r**p,self.u**p-self.v**p])
        def margins(y):
            return matrix(y[:4])@y[4:-1]-y[-1]
        for u in [1.,.5,1.5]:
            self.stats['starts']+=1
            p=np.full(4,u)
            init=simplex(matrix(p))
            if not init.success: continue
            result=minimize(lambda y:-y[-1],np.r_[p,init.x],method='SLSQP',
                    bounds=[(.5,1.5)]*4+[(0,1)]*4+[(-1,1)],
                    constraints=[{'type':'ineq','fun':margins},{'type':'eq','fun':lambda y:y[4:-1].sum()-1}],
                    options={'ftol':1e-11,'maxiter':200})
            if not np.isfinite(result.x).all(): continue
            p=np.rint(result.x[:4]*Q).astype(int)
            fit=simplex(matrix(p/Q))
            if not fit.success or fit.fun>=-1e-9:continue
            w=np.rint(fit.x[:-1]*1e12).astype(np.int64).tolist()
            try:self.check.witness(x,self.choices,p.tolist(),w)
            except AssertionError:continue
            return ['w',x,p.tolist(),w]

    def mixture(self,x):
        def columns(U):
            g=np.linspace(.5,1.5,17)
            return (U[:,None,:]**g[None,:,None]).reshape(len(U),-1)
        fit=simplex(np.vstack((1.05*columns(self.X[[x]])-columns(self.r),columns(self.u)-columns(self.v))))
        if not fit.success or fit.fun>=-1e-9:return
        mass=np.rint(fit.x[:-1]*1e12).astype(np.int64).tolist()
        try: num,den=self.check.mixture(x,self.choices,mass)
        except AssertionError:return
        self.stats['mix_margin_num']=num
        self.stats['mix_margin_den']=den
        return [x,mass]

def process(X,check,history,tag,rep,retained,witnessed):
    kept=retained.copy()
    seen=witnessed.copy()
    todo=sorted(kept-seen)
    items=[]
    mix=[]
    rows=[]
    solver=Finish(X,check,history)
    begin=clock()
    for x in todo:
        solver.stats.clear()
        t=clock()
        obj=solver.witness(x)
        wtime=clock()-t
        etime=0.
        if obj is None:
            t=clock()
            tree=solver.branch(x)
            etime=clock()-t
            if tree: obj=['e',x,tree]
        if obj:
            items.append(obj)
            if obj[0]=='w': seen.add(x)
            else: kept.remove(x)
        rows.append(dict(history=tag,rep=rep,row=x,result=obj[0] if obj else 'open',witness_s=wtime,branch_s=etime,
                         **{k:solver.stats[k] for k in ['starts','boxes','depth','intervals','box_lp_s','leaf_check_s']},
                         mixture_s=0.,mix_margin_num=0,mix_margin_den=0))
    duration=clock()-begin
    # Relaxed feasibility is a distinct diagnostic and is timed separately.
    for row in rows:
        if row['result']!='e':continue
        x=row['row']
        t=clock()
        proof=solver.mixture(x)
        row['mixture_s']=clock()-t
        if proof:
            mix.append(proof)
            for k in ['mix_margin_num','mix_margin_den']: row[k]=solver.stats[k]
    mixed={x for x,mass in mix}
    sets={'witnessed':sorted(seen),'kept':sorted(kept),'relaxed_witnessed':sorted(seen|mixed)}
    assert seen<=kept
    summary=dict(history=tag,rep=rep,initial=len(todo),added=len(seen-witnessed),excluded=len(retained-kept),
                 witnessed=len(seen),kept=len(kept),unresolved=len(kept-seen),relaxed_only=len(mix),elapsed=duration,
                 **{k:sum(row[k] for row in rows) for k in ['witness_s','branch_s','mixture_s','starts','boxes','intervals']},
                 max_depth=max((r['depth'] for r in rows),default=0),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return items,mix,sets,summary,rows

def run(data,out,reps):
    assert reps>=1
    out.mkdir(exist_ok=False,parents=True)
    xx,histories=inputs()
    X=np.asarray(xx)
    tags=sorted(t for t in histories if t.startswith('73'))
    assert len(tags)==6
    base={t:readbox(data,t) for t in tags}
    summary=[];rows=[];build=[]
    proofs=dict(cases={},sets={},relaxations={})
    simplex(np.eye(4))
    for rep in range(1,reps+1):
        t=clock()
        sky=cover(X)
        check=Checker(xx,sky)
        build.append(dict(rep=rep,cover=len(sky),seconds=clock()-t))
        assert proofs.setdefault('cover',sky)==sky
        for tag in (tags if rep%2 else tags[::-1]):
            # Reset the interval cache for independent case timings.
            check.interval.cache_clear()
            items,mix,sets,record,stats=process(X,check,histories[tag],tag,rep,*base[tag])
            for k,v in [('cases',items),('sets',sets),('relaxations',mix)]:
                assert proofs[k].setdefault(tag,v)==v
            print(tag,rep,record['witnessed'],record['unresolved'],len(mix),round(record['elapsed'],4),flush=True)
            summary.append(record)
            rows.extend(stats)
        if rep==1:write(out/'proofs.json.gz',proofs)
        csv_save(out/'times.csv',summary)
        csv_save(out/'rows.csv',rows)
        csv_save(out/'cover.csv',build)
    info={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),
          'source':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reps':reps}
    (out/'environment.json').write_text(json.dumps(info,indent=2))
    verify(data,out)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=HERE/'results')
    ap.add_argument('--output',type=Path,default=HERE/'finish')
    ap.add_argument('--reps',type=int,default=3)
    args=ap.parse_args()
    run(args.data,args.output,args.reps)
