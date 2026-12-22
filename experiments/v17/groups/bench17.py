"""Matched group tests using checked initial profiles. See PLAN.md."""
import os,sys,json,platform,hashlib,multiprocessing as mp,resource
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from statistics import median
from pathlib import Path
HOME=Path(__file__).resolve().parent
BASE=HOME.parents[1]
sys.path.insert(0,str(BASE/'v16/tree'))
import bench as b
from bench import NYC,np,load,clock,simplex,GRID,linprog,Checker,process,scipy,digest,write,csv_save,file_hash
from search import power_bounds

LEAVES=(8,32,128)
ARMS=('dominance','median','threshold','ceiling')
FIELDS=('median','threshold')
BATCH=BASE/'v14/batch/data'

def london():
    key=next(r['matrix'] for r in load(BATCH/'histories.json') if r['case_id']=='london_london_n5000_structured_linear_s73137_neutral')
    with np.load(BATCH/'matrices.npz',allow_pickle=False) as data:
        full=data[key]
    assert hashlib.sha256(full.tobytes()).hexdigest()==key
    X=full[:,:4].copy()
    histories={};users={}
    for seed in (38730,38731,38732,38733):
        rng=np.random.default_rng(seed)
        w=rng.dirichlet(np.ones(4))
        nonlinear=rng.uniform(.5,1.5,4)
        ids=rng.permutation(len(X)).tolist()
        pairs=[]
        while len(pairs)<14:
            i,j=ids.pop(),ids.pop()
            if (X[i]>X[j]).any() and (X[i]<X[j]).any():pairs.append((i,j))
        for family,p in [('linear',np.ones(4)),('nonlinear',nonlinear)]:
            if seed==38730 and family!='linear':continue
            key=f'{seed}-{family}'
            scores=X**p@w
            assert all(abs(scores[i]-scores[j])>1e-10 for i,j in pairs)
            histories[key]=[[i,j,1 if scores[i]>scores[j] else -1] for i,j in pairs]
            if seed!=38730:
                users[key]=dict(weights=w.tolist(),powers=p.tolist(),family=family,history=key)
    return X.tolist(),histories,users

def inputs(city):
    if city=='NYC':
        X,H=b.inputs()
        return X,H,'s84031'
    assert city=='London'
    X,H,_=london()
    return X,H,'38730-linear'

def users(city):
    if city=='NYC':return load(NYC/'evaluation.json')
    return london()[2]

def unique(H,dev):
    seen={digest(H[dev]):dev};names={}
    for tag in sorted(set(H)-{dev}):
        r=seen.setdefault(digest(H[tag]),tag)
        assert r!=dev
        names[tag]=r
    return names

class Catalog(b.Catalog):
    """NYC arithmetic with four dimensions and general row count."""
    def __init__(self,xx):
        self.X=X=np.array(xx)
        assert X.shape[1]==4 and X.min()>=0 and X.max()<=1
        self.q=int(X.min(1).argmax())
        self.sky=np.asarray(b.cover(X))
        self.bounds=B=[[power_bounds(z) for z in row] for row in xx]
        self.lo=np.array([[[a>>64 for a,c in z] for z in row] for row in B],dtype=np.int64)
        self.hi=self.lo+1
        self.levels=[np.unique(X[:,j],return_index=True) for j in range(4)]
        self.order=np.argsort(X.mean(1),kind='stable')[::-1]
        self.Z=X[:,None,:]**GRID[None,:,None]

def tree_index(X,pre,method,leaf):
    tree={}
    thresholds=X.max(0)*(400/441)
    def build(ids,key,axis):
        pts=X[ids]
        cut=ids[pts.argmax(axis=0)].tolist()
        split=len(ids)>leaf
        tree[key]=(ids,cut,split)
        if not split:return
        while axis<X.shape[1]:
            m=pts[:,axis] <= thresholds[axis]
            axis+=1
            if m.any() and not m.all():
                build(ids[~m],2*key+1,axis)
                build(ids[m],2*key,axis)
                return
        j=int(np.ptp(pts,axis=0).argmax())
        seq=ids[np.argsort(pts[:,j],kind='stable')]
        mid=len(seq)//2
        build(seq[mid:].copy(),2*key+1,axis)
        build(seq[:mid].copy(),2*key,axis)
    build(np.flatnonzero(pre).copy(),1,0 if method=='threshold' else X.shape[1])
    return tree

def propose(c,win,loss):
    """Generate and vet 18 directions with the same grid and margin in every arm."""
    n,d=c.X.shape
    bank=[];seen=np.zeros(n,bool);blocks=[]
    assert 21*(2**24+4)*(2**32+1)<2**63
    for power in (2,1):
        Y=c.X**(power*.5)
        A=Y[win]-Y[loss]
        sol=simplex(A)
        candidates=[]
        if sol.success and sol.fun<-1e-10:
            candidates.append(sol.x[:-1])
        for axis in np.eye(d):
            for sign in (1,-1):
                sol=linprog(axis*sign,A_ub=-A,b_ub=-np.full(len(A),1e-5),
                            A_eq=[[1.]*d],b_eq=[1.],bounds=(0,None),options={'threads':1})
                if sol.success:candidates.append(sol.x)
        if not candidates:continue
        W=np.rint(np.array(candidates).T*2**24).astype(np.int64)
        assert W.min()>=0 and 0<W.sum(0).min()<=W.sum(0).max()<=2**24+4
        L=c.lo[:,:,power-1]
        scores=L@W;hi=scores+W.sum(0)
        ok=(scores[win]>hi[loss]).all(0)
        if not ok.any():continue
        W=W[:,ok]
        target=20*hi[:,ok].max(0)
        seen|=(21*scores[:,ok]>=target).any(1)
        blocks.append((L,W,target))
        bank.extend([[power,w.tolist()] for w in W.T])
    return bank,seen,blocks

def probes(tree,blocks):
    J=np.arange(4)
    c=np.asarray([corner for _,corner,_ in tree.values()])
    safe=np.zeros(len(tree),bool)
    for L,W,T in blocks:
        safe|=(21*(L[c,J]@W)>=T).any(1)
    return {key for key,flag in zip(tree,safe) if flag}

def solve(c,tree,h,tag,rep,method,checker):
    checker.interval.cache_clear()
    start=clock()
    win,loss=map(np.array,zip(*[(i,j) if a==1 else (j,i) for i,j,a in h]))
    assert len(win)==len(loss)==14 and all(abs(s)==1 for i,j,s in h)
    X=c.X
    n,d=X.shape
    kept=c.pre.copy()
    bank,seen,blocks=propose(c,win,loss)
    assert (kept|~seen).all()
    bank_size=int(seen.sum())
    mark=clock()
    skip=probes(tree,blocks) if tree else set()
    ready=clock()
    deltas=(c.Z[win]-c.Z[loss]).reshape(len(win),-1).T
    log=[]
    ct=Counter()
    dims=np.arange(d)
    for stage,rs in enumerate([np.array([c.q]),c.sky]):
        if n==5000 and not stage:continue  # same full skyline for all London rules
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
        if tree:
            def visit(key):
                ids,corner,split=tree[key]
                remaining=kept[ids]
                if not remaining.any():return
                # A witnessed descendant precludes a successful corner proof.
                if key in skip or seen[ids].any():ct['skipped']+=1
                elif attempt('node',key,corner):return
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
    out=dict(bank=bank,events=log,kept=sorted(retained),witnessed=sorted(witnessed),finish=follow,end=sets['kept'],end_witnessed=sets['witnessed'])
    stats={key:ct[key] for key in ('node_tests','node_cuts','node_removed','row_tests','row_cuts','row_removed','profiles','lp_s','check_s','witness_s')}
    stats.update(bank_profiles=len(bank),bank_rows=bank_size,skipped=ct['skipped'],profile_s=mark-start,probe_s=ready-mark,node_failed=ct['node_tests']-ct['node_cuts'],row_failed=ct['row_tests']-ct['row_cuts'],
                 row_open=ct['row_tests']-ct['row_cuts']-ct['profiles'],base_s=prefinish,refine_s=rec['elapsed'],
                 cached_s=prefinish+rec['elapsed'],initial_open=rec['initial'],new_w=rec['added'],new_e=rec['excluded'],
                 unresolved=rec['unresolved'],size=rec['kept'],boxes=rec['boxes'],peak_rss_kib=rec['peak_rss_kib'],proof=digest(out))
    return out,stats


def metadata():
    sources=(HOME/'bench17.py',HOME/'PLAN.md',b.HOME/'bench.py',NYC/'search.py',NYC/'check.py',NYC/'finish.py',NYC/'finish_check.py',NYC/'proof/verify.py',
             NYC/'proof/catalog.json',NYC/'evaluation.json',NYC/'histories.json',BATCH/'matrices.npz',BATCH/'histories.json')
    return {str(p.relative_to(BASE)):file_hash(p) for p in sources}

def job(arg):
    city,dest,cpu=arg
    os.sched_setaffinity(0,{cpu})
    dest=dest/city
    dest.mkdir(exist_ok=True,parents=True)
    X,H,dev=inputs(city)
    aliases=unique(H,dev)
    tags=sorted(set(aliases.values()))
    simplex(np.eye(4))
    start=clock()
    c=Catalog(X)
    T=clock()
    info=c.fit_range()
    V=clock()
    checker=Checker(X,c.sky.tolist())
    finish=clock()
    assert (c.pre==c.precan).all()
    setup=dict(cpu=cpu,construction=T-start,range_s=V-T,checker_s=finish-V,common_s=finish-start,range_count=int(c.pre.sum()),skyline=len(c.sky))
    trees={};indexinfo={}
    for method in FIELDS:
        for leaf in LEAVES:
            t=clock()
            tree=tree_index(c.X,c.pre,method,leaf)
            elapsed=clock()-t
            trees[method,leaf]=tree
            indexinfo[f'{method}{leaf}']=dict(nodes=len(tree),build_s=elapsed,bytes=b.size_tree(tree),
                            signature=digest([[k,ids.tolist(),cut] for k,(ids,cut,_) in tree.items()]))
    write(dest/'setup.gz',dict(setup=setup,index=indexinfo,pre=np.flatnonzero(c.pre).tolist(),masses=c.prelog,
                               rivals=c.sky.tolist(),features=digest(X),histories=H,development=dev))
    print(city,'Setup',setup,flush=True)
    results=[];hashes={}
    def trial(tag,phase,rep,pos,method,leaf):
        obj,r=solve(c,trees.get((method,leaf)),H[tag],tag,rep,method,checker)
        key=f'{tag}_{method}{leaf}'
        assert hashes.setdefault(key,r['proof'])==r['proof']
        if rep==0:write(dest/f'{key}.gz',obj)
        row=dict(tag=tag,phase=phase,rep=rep,position=pos,method=method,leaf=leaf,**r)
        row['tree_s']=indexinfo[f'{method}{leaf}']['build_s'] if leaf else 0.
        row['prepared_s']=r['cached_s']+setup['common_s']+row['tree_s']
        results.append(row)
        csv_save(dest/'trials.csv',results)
        print(city,tag,method,leaf,rep,r['row_tests'],r['node_tests'],round(r['cached_s'],3),r['size'],r['unresolved'],flush=True)
    for rep in range(3):
        for i,leaf in enumerate(LEAVES[rep:]+LEAVES[:rep]):
            for j,method in enumerate(FIELDS[::(1 if (rep+i)%2==0 else -1)]):
                trial(dev,'tune',rep,2*i+j,method,leaf)
    selected={m:min(LEAVES,key=lambda l:median(r['cached_s'] for r in results if r['leaf']==l and r['method']==m)) for m in FIELDS}
    (dest/'selected.json').write_text(json.dumps(selected,indent=2))
    print(city,'Selected',selected,flush=True)
    for i,tag in enumerate(tags):
        for rep in range(4):
            k=(i+rep)%4
            for pos,m in enumerate(ARMS[k:]+ARMS[:k]):
                trial(tag,'test',rep,pos,m,selected.get(m,0))
    print(city,'Finished',len(results),'measurements.',flush=True)
    return len(results)

def launch(dest):
    cpus=sorted(os.sched_getaffinity(0))[:2]
    env=dict(cpus=cpus,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,os=platform.platform(),
             cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),
             sources=metadata(),threads=1,selector='minimum median online time on held-out development history',reps=4)
    dest.mkdir(exist_ok=False,parents=True)
    (dest/'environment.json').write_text(json.dumps(env,indent=2))
    with ProcessPoolExecutor(max_workers=len(cpus),mp_context=mp.get_context('spawn')) as pool:
        results=list(pool.map(job,[(city,dest,cpus[i%len(cpus)]) for i,city in enumerate(('NYC','London'))]))
    print(results,flush=True)
if __name__=='__main__':
    launch(Path(sys.argv[1]))
