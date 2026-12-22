"""Continuous-power membership search with separate, integer-checked proof admission."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,sys,hashlib,json,gzip,math,time,csv,resource,platform
from pathlib import Path
from collections import Counter
import numpy as np
import scipy
import warnings
from scipy.optimize import linprog,OptimizeWarning
warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*")
from proof.verify import power_bounds,positive
if not __debug__:
    raise RuntimeError('Run without -O')
clock=time.perf_counter
BASE=Path(__file__).resolve().parent
GRID=np.linspace(.5,1.5,17)
Q=1<<32
M=50000000
assert 21*(M+4)*Q<2**63

def loadfile(name,expected):
    raw=(BASE/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==expected
    return json.loads(raw)

def write(path, data):
    temp=path.with_suffix('.part')
    temp.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    temp.replace(path)

def csv_save(path,entries):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)

def simplex(A):
    # Find a unit-mass vector maximizing the smallest entry of A w.
    k,d=A.shape
    return linprog([0.]*d+[-1.],A_ub=np.c_[-A,np.ones(k)],b_ub=np.zeros(k),
                   A_eq=[[1.]*d+[0.]],b_eq=[1.],bounds=[(0,None)]*d+[(None,None)],
                   method='highs-ds', options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})

class Catalog:
    def __init__(self,xx):
        self.X=X=np.array(xx)
        assert X.shape==(17167,4) and X.min()>=0 and X.max()<=1
        self.q=q=int(X.min(1).argmax())
        above=np.flatnonzero((X>X[q]).any(1)).tolist()+[q]
        self.sky=sky=np.array([i for i in above if not ((X[above]>=X[i]).all(1)&(X[above]>X[i]).any(1)).any()])
        self.bounds=B=[[power_bounds(z) for z in row] for row in xx]
        # Use coarser 32-bit enclosures for whole-catalog witness scans.
        self.lo=np.array([[[a>>64 for a,b in z] for z in row] for row in B],dtype=np.int64)
        self.hi=self.lo+1
        self.levels=[np.unique(X[:,j],return_index=True) for j in range(4)]
        self.order=np.argsort(X.mean(1),kind='stable')
        self.Z=X[:,None,:]**GRID[None,:,None]
    def fit_range(self):
        start=clock()
        lo,hi=self.lo[:,:,0],self.hi[:,:,0]
        can=(21*lo>20*hi.max(0)).any(1)
        no=(20*lo[self.q]>21*hi).all(1)
        assert not (no&can).any()
        A=self.Z[:,0,:]
        log={}
        lptime=0.
        for i in np.flatnonzero(~(can|no)).tolist():
            t=clock()
            sol=simplex(1.05*A[i]-A[self.sky])
            lptime+=clock()-t
            if not sol.success:continue
            if sol.fun<0:
                w=np.rint(sol.x[:-1]*M).astype('int64')
                assert min(w)>=0 and 0<sum(w)<=M+4
                if 21*(lo[i]@w)>20*(hi@w).max():
                    can[i]=True
                    log[i]=w.tolist()
            else:
                m=np.rint(-sol.ineqlin.marginals*M).astype('int64')
                if np.any(m<0) or not 0<sum(m)<=M+4:continue
                if (20*(m@lo[self.sky])>21*sum(m)*hi[i]).all():
                    no[i]=True
                    log[i]={int(k):int(a) for k,a in zip(self.sky,m) if a}
        self.pre=~no
        self.precan=can
        self.prelog=log
        return dict(range_possible=int(can.sum()),range_kept=int(self.pre.sum()),range_seconds=clock()-start,
                    range_lp_seconds=lptime,exceptional_proofs=len(log),skyline=len(self.sky))
    def proof_box(self, x, rivals, pi, lam, wins, losses, extend):
        # LP left sides at the grid determine proposed coordinate ceilings only.
        D=sum(map(int,pi))
        if D<=0 or (pi<0).any() or (lam<0).any():return
        coef=Counter()
        for a,b in zip(rivals,pi):
            if b:coef[int(a)]+=20*int(b)
        for a,b,v in zip(wins,losses,lam):
            if v:
                coef[int(a)]-=20*int(v)
                coef[int(b)]+=20*int(v)
        if extend:
            H=sum(float(m)*self.Z[k] for k,m in coef.items())/(21*D)
            proposed=(np.clip(H,0,1)**(1/GRID[:,None])).min(0)
        cut=[]
        for j in range(4):
            idx=x
            if extend:
                vals,inds=self.levels[j]
                desired=.96*proposed[j]+.04*self.X[x,j]
                idx=int(inds[max(0,np.searchsorted(vals,desired,side='right')-1)])
                if self.X[idx,j]<self.X[x,j]:idx=x
            for trial in dict.fromkeys([idx,x]):
                c=coef.copy()
                c[trial]-=21*D
                keys=[k for k,v in c.items() if v]
                terms=[c[k] for k in keys]
                left=[self.bounds[k][j][0] for k in keys]
                right=[self.bounds[k][j][2] for k in keys]
                try:positive(terms,left,right,24)
                except AssertionError:continue
                cut.append(trial)
                break
            if len(cut)<=j:return
        return cut
    def witness(self, x, p, wins, losses):
        # Search at the snapped powers, then verify a pure profile on all rows.
        ids=np.r_[self.sky,wins,losses,[x]]
        powers=p*.5
        Z=self.X[ids]**powers
        k=len(self.sky)
        h=len(wins)
        sol=simplex(np.vstack([1.05*Z[-1]-Z[:k],Z[k:k+h]-Z[k+h:k+h*2]]))
        if not sol.success or sol.fun>=-1e-9:return
        w=np.rint(sol.x[:-1]*M).astype(np.int64)
        if min(w)<0 or not 0<sum(w)<=M+4:return
        lower=self.lo[:,np.arange(4),p-1]@w
        upper=lower+sum(w)
        if not (lower[wins]>upper[losses]).all():return
        members=21*lower>20*upper.max()
        if members[x]:
            return members,[p.tolist(),w.tolist()]

def run(c,history,tag,repeat,transfer=True):
    begin=clock()
    win,loss=map(np.array,zip(*[(i,j) if a==1 else (j,i) for i,j,a in history]))
    assert len(win)==len(loss)==14
    X=c.X
    n,d=X.shape
    kept=c.pre.copy()
    seen=np.zeros(n,bool)
    deltas=(c.Z[win]-c.Z[loss]).reshape(len(win),-1).T
    stats=[]
    objects=[]
    ct=Counter()
    def record(stage):
        assert (kept|~seen).all()
        stats.append(dict(history=tag,rep=repeat,method='box' if transfer else 'row',
            stage=stage,elapsed=clock()-begin,kept=int(kept.sum()),witnessed=int(seen.sum()),
            unresolved=int((kept&~seen).sum()),tested=ct['tested'],proofs=ct['proofs'],
            profiles=ct['profiles'],lp_sec=ct['lp_sec'],check_sec=ct['check_sec'],
            witness_sec=ct['witness_sec'],peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    record('range')
    for name,rs in [('single',np.array([c.q])),('joint',c.sky)]:
        k=len(rs)
        variable=k+len(win)
        A=np.c_[-c.Z[rs].reshape(k,-1).T,deltas,np.ones(d*len(GRID))]
        E=np.r_[np.ones(k),np.zeros(len(win)+1)][None,:]
        cost=np.r_[np.zeros(variable),-1.]
        bounds=[(0,None)]*variable+[(None,None)]
        tested=0
        for x in c.order.tolist():
            if not kept[x] or seen[x]:continue
            t=clock()
            tested+=1
            ct['tested']+=1
            sol=linprog(cost,A_ub=A,b_ub=-1.05*c.Z[x].ravel(),A_eq=E,b_eq=[1.],
                        bounds=bounds,method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            ct['lp_sec']+=clock()-t
            if sol.success and sol.fun < -1e-9:
                t=clock()
                pi=np.rint(sol.x[:k]*1e10).astype(np.int64)
                lam=np.rint(sol.x[k:-1]*1e10).astype(np.int64)
                cut=c.proof_box(x,rs,pi,lam,win,loss,transfer)
                if cut is not None:
                    if transfer:
                        kept &= ~(X<=X[cut,np.arange(d)]).all(1)
                    else:kept[x]=False
                    assert not kept[x]
                    ct['proofs']+=1
                    objects.append(['exclude',x,cut,{int(r):int(v) for r,v in zip(rs,pi) if v},lam.tolist()])
                ct['check_sec']+=clock()-t
            elif sol.success:
                t=clock()
                atoms=-sol.ineqlin.marginals.reshape(len(GRID),d)
                p=np.rint(2*(GRID@atoms)/np.maximum(atoms.sum(0),1e-13)).clip(1,3).astype(int)
                for proposal in ([p] if name=='single' else [p,np.ones(d,int),np.full(d,2),np.full(d,3)]):
                    obj=c.witness(x,proposal,win,loss)
                    if obj is not None:
                        ids,profile=obj
                        seen|=ids
                        ct['profiles']+=1
                        objects.append(['witness',x,profile])
                        break
                ct['witness_sec']+=clock()-t
            if tested in [1,4,8,16,32,64,128,256,512,1024,2048,4096]:
                record(name+str(tested))
        record(name)
    return stats,objects,np.where(kept)[0].tolist(),np.where(seen)[0].tolist()

def go():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reps',type=int,default=3)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    h=loadfile('histories.json','91289f012a7a70558ccff653d522e2a06c9987d4ac83954041bdfcebeb34256a')
    X=loadfile('proof/catalog.json','da4abe889d28fd21571d347fb24f01a6242b0a384deccb2554fa1815ee2c8f90')['X']
    simplex(np.eye(4))
    meta={'python':sys.version,'scipy':scipy.__version__,'numpy':np.__version__,'platform':platform.platform(),
          'source':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reps':args.reps}
    (out/'environment.json').write_text(json.dumps(meta,indent=2))
    allrows=[]
    preps=[]
    reference={}
    for rep in range(1,args.reps+1):
        start=clock()
        c=Catalog(X)
        pre=clock()-start
        preps.append(dict(rep=rep,build=pre,**c.fit_range()))
        csv_save(out/'preprocess.csv',preps)
        print('Preprocessing',preps[-1],flush=True)
        if rep==1:
            write(out/'range.json.gz',dict(masses=c.prelog,pre=np.flatnonzero(c.pre).tolist()))
        tasks=[(a,b) for a in ['s84031',*[k for k in h if k!='s84031']] for b in (True,False) if b or a=='s84031']
        if args.smoke:tasks=tasks[:1]
        if rep%2==0:tasks.reverse()
        for tag,transfer in tasks:
            name=tag+('_box' if transfer else '_row')
            stats,objects,kept,seen=run(c,h[tag],tag,rep,transfer)
            allrows.extend(stats)
            if rep==1:
                write(out/(name+'.json.gz'),dict(kept=kept,witnessed=seen,objects=objects))
            assert reference.setdefault(name,(kept,seen))==(kept,seen)
            print(name,[(s['stage'],round(s['elapsed'],3),s['kept'],s['unresolved'],s['tested']) for s in stats if s['stage'] in ('single64','single','joint')],flush=True)
            csv_save(out/'times.csv',allrows)
if __name__=='__main__':go()
