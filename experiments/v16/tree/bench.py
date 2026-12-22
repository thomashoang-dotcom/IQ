"""Fixed k-d cells and two free-pivot controls. Uses only the original NYC features and replies during search."""
import os, sys, json, hashlib, platform, resource, argparse, multiprocessing as mp
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
HOME=Path(__file__).resolve().parent
NYC=HOME.parents[1]/'v14'/'nyc'
sys.path.insert(0,str(NYC))
from search import Catalog, simplex, clock, np, csv_save, write, scipy, linprog, GRID
from finish import inputs, Checker, cover, process
from check import load
if not __debug__: raise RuntimeError("Python assertions are required")
ARMS=('dominance','tree','ceiling')
LEAF=8
def file_hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(v):
    return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()

def histories():
    H=inputs()[1]
    assert H['73141-linear']==H['73141-nonlinear']
    tags=sorted(t for t in H if t.startswith('73') and t!='73141-nonlinear')
    assert len({digest(H[t]) for t in tags})==len(tags)==5
    return tags

def arms(i,rep):
    r=(i+rep)%3
    return ARMS[r:]+ARMS[:r]

def make_tree(X,pre):
    # Maximal spread axis, stable increasing coordinate order, right (high) child first.
    tree={}
    def build(ids,k):
        pts=X[ids]
        cut=ids[pts.argmax(axis=0)].tolist()
        split=len(ids)>LEAF
        tree[k]=(ids,cut,split)
        if split:
            j=int(np.ptp(pts,axis=0).argmax())
            seq=ids[np.argsort(pts[:,j],kind='stable')]
            m=len(ids)//2
            build(seq[m:].copy(),2*k+1)
            build(seq[:m].copy(),2*k)
    build(np.flatnonzero(pre).copy(),1)
    return tree

def size_tree(tree):
    # All owned arrays include their host storage. Count each reachable object only once.
    seen=set()
    def size(obj):
        if id(obj) in seen:return 0
        seen.add(id(obj))
        total=sys.getsizeof(obj)
        if isinstance(obj,dict):return total+sum(size(k)+size(v) for k,v in obj.items())
        if isinstance(obj,(list,tuple)):return total+sum(size(v) for v in obj)
        if isinstance(obj,np.ndarray):assert obj.flags.owndata
        return total
    return size(tree)

def solve(c,tree,h,tag,rep,method,checker):
    checker.interval.cache_clear()
    start=clock()
    win,loss=map(np.array,zip(*[(i,j) if a==1 else (j,i) for i,j,a in h]))
    assert len(win)==len(loss)==14 and all(abs(s)==1 for i,j,s in h)
    X=c.X
    n,d=X.shape
    kept=c.pre.copy()
    seen=np.zeros(n,bool)
    deltas=(c.Z[win]-c.Z[loss]).reshape(len(win),-1).T
    log=[]
    ct=Counter()
    dims=np.arange(d)
    for stage,rs in enumerate([np.array([c.q]),c.sky]):
        k=len(rs)
        variable=k+len(win)
        A=np.c_[-c.Z[rs].reshape(k,-1).T,deltas,np.ones(d*len(GRID))]
        E=np.r_[np.ones(k),np.zeros(len(win)+1)][None,:]
        cost=np.r_[np.zeros(variable),-1.]
        bounds=[(0,None)]*variable+[(None,None)]
        def attempt(kind,idx,corner=None):
            # No target scores, grid additions, new rivals, or witnesses at artificial corners.
            entry=[stage,kind,idx]
            log.append(entry)
            ct[kind+'_tests']+=1
            t=clock()
            rhs=c.Z[idx] if kind=='row' else c.Z[corner,:,dims].T
            sol=linprog(cost,A_ub=A,b_ub=-1.05*rhs.ravel(),A_eq=E,b_eq=[1.],
                        bounds=bounds,method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            ct['lp_s']+=clock()-t
            if sol.success and sol.fun < -1e-9:
                t=clock()
                pi=np.rint(sol.x[:k]*1e10).astype(np.int64)
                lam=np.rint(sol.x[k:-1]*1e10).astype(np.int64)
                if kind=='row':
                    cut=c.proof_box(idx,rs,pi,lam,win,loss,method=='ceiling')
                else:
                    # Supply exactly four temporary enclosures for a candidate-only check.
                    # This entry cannot appear in rs, the skyline, X, or the answers.
                    assert len(c.bounds)==n
                    c.bounds.append([c.bounds[i][j] for j,i in enumerate(corner)])
                    try: admitted=c.proof_box(n,rs,pi,lam,win,loss,False)
                    finally:c.bounds.pop()
                    cut=corner if admitted is not None else None
                if cut is not None:
                    before=kept.sum()
                    kept[:] &= ~(X<=X[cut,dims]).all(1)
                    removed=int(before-kept.sum())
                    assert removed>0 and not (seen&~kept).any()
                    ct[kind+'_cuts']+=1
                    ct[kind+'_removed']+=removed
                    entry.extend(['exclude',cut,{int(r):int(v) for r,v in zip(rs,pi) if v},lam.tolist(),removed])
                ct['check_s']+=clock()-t
                if cut is not None:return True
            elif sol.success and kind=='row':
                t=clock()
                atoms=-sol.ineqlin.marginals.reshape(len(GRID),d)
                p=np.rint(2*(GRID@atoms)/np.maximum(atoms.sum(0),1e-13)).clip(1,3).astype(int)
                for proposal in ([p] if not stage else [p,np.ones(d,int),np.full(d,2),np.full(d,3)]):
                    obj=c.witness(idx,proposal,win,loss)
                    if obj is not None:
                        ids,profile=obj
                        seen[:] |= ids
                        ct['profiles']+=1
                        entry.extend(['witness',profile])
                        break
                ct['witness_s']+=clock()-t
            if len(entry)==3:entry.append('open')
            return False
        if method=='tree':
            def visit(key):
                ids,corner,split=tree[key]
                remaining=kept[ids]
                if not remaining.any():return
                # A witnessed descendant precludes a successful corner proof.
                if not seen[ids].any() and attempt('node',key,corner):return
                if split:
                    visit(2*key+1)
                    visit(2*key)
            visit(1)
        # All live, unwitnessed rows from failed leaves are pooled for the same global order.
        for x in c.order.tolist():
            if kept[x] and not seen[x]:attempt('row',x)
    retained,witnessed=set(np.flatnonzero(kept).tolist()),set(np.flatnonzero(seen).tolist())
    prefinish=clock()-start
    follow,_,sets,rec,_=process(X,checker,h,tag,rep,retained,witnessed)
    out=dict(events=log,kept=sorted(retained),witnessed=sorted(witnessed),finish=follow,end=sets['kept'],end_witnessed=sets['witnessed'])
    stats={key:ct[key] for key in ('node_tests','node_cuts','node_removed','row_tests','row_cuts','row_removed','profiles','lp_s','check_s','witness_s')}
    stats.update(node_failed=ct['node_tests']-ct['node_cuts'],row_failed=ct['row_tests']-ct['row_cuts'],
                 row_open=ct['row_tests']-ct['row_cuts']-ct['profiles'],base_s=prefinish,refine_s=rec['elapsed'],
                 cached_s=prefinish+rec['elapsed'],initial_open=rec['initial'],new_w=rec['added'],new_e=rec['excluded'],
                 unresolved=rec['unresolved'],size=rec['kept'],boxes=rec['boxes'],peak_rss_kib=rec['peak_rss_kib'],proof=digest(out))
    return out,stats

def job(arg):
    cpu,tags,dest,reps=arg
    os.sched_setaffinity(0,{cpu})
    xx,h=inputs()
    simplex(np.eye(4))
    start=clock()
    c=Catalog(xx)
    c.order=c.order[::-1]
    t=clock()
    info=c.fit_range()
    after=clock()
    checker=Checker(xx,cover(c.X))
    u=clock()
    tree=make_tree(c.X,c.pre)
    v=clock()
    assert np.flatnonzero(c.pre).tolist()==load(NYC/'results/range.json.gz')['pre']
    meta=dict(cpu=cpu,catalog_s=t-start,range_s=after-t,cover_s=u-after,tree_s=v-u,
              common_s=u-start,range_info=info,tree_bytes=size_tree(tree),nodes=len(tree),
              index=digest([[k,node[0].tolist(),node[1]] for k,node in tree.items()]))
    (dest/f'preparation-{cpu}.json').write_text(json.dumps(meta,indent=2))
    print('Ready',cpu,meta,flush=True)
    rows=[]
    for tag,i in tags:
        sigs={}
        for rep in range(reps):
            for pos,method in enumerate(arms(i,rep)):
                obj,stats=solve(c,tree,h[tag],tag,rep+1,method,checker)
                assert sigs.setdefault(method,stats['proof'])==stats['proof']
                if rep==0:write(dest/f'{tag}_{method}.json.gz',obj)
                row=dict(history=tag,rep=rep+1,position=pos+1,arm=method,cpu=cpu,
                         cold_sum_s=stats['cached_s']+meta['common_s']+(meta['tree_s'] if method=='tree' else 0),**stats)
                rows.append(row)
                print(tag,rep+1,method,stats['node_tests'],stats['row_tests'],round(stats['cached_s'],3),stats['size'],stats['unresolved'],flush=True)
                csv_save(dest/f'partial-{cpu}.csv',rows)
    return rows

def launch(dest,workers=3,smoke=False):
    enabled=sorted(os.sched_getaffinity(0))
    cpus=enabled[:1 if smoke else workers]
    reps=1 if smoke else 3
    tags=histories()[:1] if smoke else histories()
    tasks=[(tags[i],i) for i in ([0] if smoke else [4,0,2,1,3])]
    if len(cpus)==3:groups=[[tasks[0]],[tasks[1],tasks[3]],[tasks[2],tasks[4]]]
    elif len(cpus)==2:groups=[[tasks[0],tasks[3]],[tasks[1],tasks[2],tasks[4]]]
    else:groups=[tasks]
    dest.mkdir(parents=True,exist_ok=False)
    files={p:file_hash(NYC/p) for p in ('search.py','check.py','proof/verify.py','proof/catalog.json','finish.py','finish_check.py','histories.json','results/range.json.gz','finish/proofs.json.gz','evaluation.json')}
    env=dict(cpus=cpus,program=file_hash(Path(__file__)),files=files,python=sys.version,platform=platform.platform(),
             numpy=np.__version__,scipy=scipy.__version__,reps=reps,smoke=smoke,tags=tags,groups=groups,
             leaf=LEAF,split='widest axis, stable median, high child first, all levels',
             candidate='fixed node maximum or real row, two passes, global high mean row order',
             budget='one range and 14 fixed comparisons, no volunteered statements',evaluation='after execution',
             clock='resident features through proof and witness search and refinement, excluding preparation and ancillary relaxed diagnosis')
    (dest/'environment.json').write_text(json.dumps(env,indent=2))
    with ProcessPoolExecutor(max_workers=len(cpus),mp_context=mp.get_context('spawn')) as pool:
        trialsets=list(pool.map(job,[(cpu,t,dest,reps) for cpu,t in zip(cpus,groups)]))
    csv_save(dest/'trials.csv',[row for group in trialsets for row in group])
    for cpu in cpus:(dest/f'partial-{cpu}.csv').unlink()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args()
    launch(a.output,smoke=a.smoke)
