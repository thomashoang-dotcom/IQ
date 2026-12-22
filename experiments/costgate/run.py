"""CPU cost gate with fresh off-seed calibration. The evaluator runs separately."""
from pathlib import Path
import os,sys,json,csv,argparse,hashlib,platform,statistics
HERE=Path(__file__).resolve().parent
B=HERE.parent/'v14'/'batch'
sys.path.insert(0,str(B))
import batch as b
b.DATA=B/'data'
from downstream import report,cKDTree,distance
from batch import np,ns,sha,hashmask,v,scipy
if not __debug__: raise RuntimeError('Use assertions.')
METHODS=['skip','verify','policy']
PLANS=['index','scan','distribution']
SEEDS=[73137,73139,73141]
K=12
S=128
def identity():
    return {str(p.relative_to(HERE.parent)):sha(p.read_bytes()) for p in
     [HERE/'run.py',HERE/'PLAN.md',B/'data'/'hashes.json',*[B/(s+'.py') for s in ['batch','downstream','ranges','verifier']]]}
def store(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(path)
def savecsv(path,data):
    tmp=path.with_suffix('.tmp')
    b.write(tmp,data)
    tmp.replace(path)
def inputs():
    obs,mats=b.data()
    selected=[o for o in obs if o['n'] in [10000,15000]]
    assert len(selected)==12 and all(o['city']=='London' and len(o['history'])==14 for o in selected)
    R={}; sets={}
    for o in selected:
        h=o['matrix']
        if h not in R:
            obj=b.load(B/'results'/('range_'+h[:16]+'.gz'))
            R[h],_,_=b.classify(mats[h],obj['log'])
            assert obj['matrix']==h and obj['mask']==hashmask(R[h])
        sets[o['seed'],o['n'],o['truth']]=o
    assert len(sets)==12 and len(R)==6
    for i in SEEDS:
        a=sets[i,15000,'linear']; d=sets[i,15000,'nonlinear']
        assert a['matrix']==d['matrix'] and a['history']==d['history']
    return sets,mats,R
def measure(X,M,plan,idx):
    if plan!='distribution': return report(X,M,idx if plan=='index' else None)
    # Exclude precisely one zero self-distance. The kth distance among
    # all others is at zero-based position k when self is included.
    rows=np.flatnonzero(M)
    out=np.empty((len(rows),3))
    q=[(k*(len(X)-1)+9)//10 for k in (1,5,9)]
    for off in range(0,len(rows),64):
        d=distance.cdist(X[rows[off:off+64]],X,metric='sqeuclidean')
        d.partition(q,axis=1)
        out[off:off+len(d)]=np.sqrt(d[:,q])
    return out
def verify(X,R,hist):
    obj=b.propose(X,R,hist,'mixed',limit=K)
    keep=R.copy()
    for p in obj['proofs']:
        z=np.array([float.fromhex(t) for t in p['limits']])
        keep &= ~(X<=z).all(axis=1)
    return keep,obj
def prediction(calib,seed):
    groups={}
    for row in calib:
        if row['seed']!=seed: groups.setdefault(row['case_id'],[]).append(row)
    assert len(groups)==4 and all(len(g)==3 for g in groups.values())
    t=statistics.mean(statistics.median(r['ms'] for r in group) for group in groups.values())
    f=statistics.mean((g[0]['before']-g[0]['after'])/g[0]['before'] for g in groups.values())
    return t,f
def decide(X,R,plan,idx,t,f):
    rows=np.flatnonzero(R)
    sample=np.random.default_rng(92617).choice(rows,size=S,replace=False)
    m=np.zeros(len(R),dtype=bool)
    m[sample]=True
    tic=ns()
    result=measure(X,m,plan,idx)
    cost=(ns()-tic)/1e6
    return cost*len(rows)*f/S>t,cost,m,result
def rotate(seq,i):
    k=i%len(seq)
    return seq[k:]+seq[:k]
def run(dest,cpu):
    if hasattr(os,'sched_setaffinity'):
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0)) if cpu is None else cpu})
    sets,mats,masks=inputs()
    dest.mkdir(exist_ok=True,parents=True)
    env=dict(files=identity(),python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,cpu=sorted(os.sched_getaffinity(0)),threads=1,
       hardware=next((z.split(':')[1].strip() for z in Path('/proc/cpuinfo').read_text().splitlines() if z.startswith('model name')),'unknown'))
    if (dest/'environment.json').exists():
        assert json.loads((dest/'environment.json').read_text())==env,'Use a fresh output path after a source or environment change.'
    store(dest/'environment.json',env)
    x=sets[73137,10000,'linear']; X=mats[x['matrix']]; R=masks[x['matrix']]
    tree=cKDTree(X)
    for plan in PLANS: measure(X,np.arange(len(X))<128,plan,tree)
    verify(X,R,x['history'])
    cal=[]
    if (dest/'calibration.json').exists(): cal=json.loads((dest/'calibration.json').read_text())
    else:
        train=[z for z in sets.values() if z['n']==10000]
        for rep in range(3):
            for o in rotate(train,rep*2):
                X=mats[o['matrix']]; R=masks[o['matrix']]
                t0=ns()
                M,obj=verify(X,R,o['history'])
                ms=(ns()-t0)/1e6
                assert np.array_equal(v.replay(X,R,o['history'],obj['proofs']),M)
                cal.append(dict(rep=rep+1,seed=o['seed'],case_id=o['case_id'],before=int(R.sum()),after=int(M.sum()),mask=hashmask(M),ms=ms,proofs=obj['proofs'] if rep==0 else []))
        store(dest/'calibration.json',cal)
    savecsv(dest/'calibration.csv',[{k:v for k,v in r.items() if k!='proofs'} for r in cal])
    forecasts={seed:prediction(cal,seed) for seed in SEEDS}
    print('calibrated',forecasts,flush=True)
    trees={};build={}
    for seed in SEEDS:
        X=mats[sets[seed,15000,'linear']['matrix']]
        tic=ns()
        trees[seed]=cKDTree(X)
        build[seed]=(ns()-tic)/1e6
    if not (dest/'tree_build_ms.json').exists(): store(dest/'tree_build_ms.json',build)
    rows=[]
    for rep in range(3):
      for seed in rotate(SEEDS,rep):
        i=SEEDS.index(seed)
        o=sets[seed,15000,'linear']
        X=mats[o['matrix']]; R=masks[o['matrix']]; hist=o['history']
        idx=trees[seed]; t,f=forecasts[seed]
        record=dest/f'run_{seed}_{rep+1}.json'
        if record.exists():
            rows.extend(json.loads(record.read_text())['trials'])
            continue
        fresh=[];proofs=None
        checks={}
        for p,plan in enumerate(rotate(PLANS,i+rep)):
            outputs={}
            for pos,arm in enumerate(rotate(METHODS,rep+i+PLANS.index(plan))):
                t0=ns()
                if arm=='policy':
                    use,probe,sample,svals=decide(X,R,plan,idx,t,f)
                else:use=arm=='verify';probe=0
                t1=ns()
                if use: M,obj=verify(X,R,hist)
                else: M=R.copy()
                t2=ns()
                D=measure(X,M,plan,idx)
                t3=ns()
                if use:
                    assert len(obj['pivots'])==K and hashmask(M)==obj['live'][K]
                    if proofs is None: proofs=obj['proofs']
                    assert proofs==obj['proofs']
                    assert np.array_equal(v.replay(X,R,hist,proofs),M)
                assert np.all(np.isfinite(D)) and np.all(np.diff(D,axis=1)>=0)
                outputs[arm]=(M,D)
                fresh.append(dict(seed=seed,rep=rep+1,plan=plan,arm=arm,position=pos+1,verification=int(use),range_rows=int(R.sum()),kept=int(M.sum()),
                    estimate_verify_ms=t,estimate_fraction=f,probe_ms=probe,estimate_saving_ms=probe*R.sum()*f/S,
                    decision_ms=(t1-t0)/1e6,mask_ms=(t2-t1)/1e6,work_ms=(t3-t2)/1e6,total_ms=(t3-t0)/1e6,
                    mask_hash=hashmask(M),distance_hash=sha(D.tobytes())))
            full=outputs['skip'][1]
            for M,D in outputs.values(): assert np.allclose(D,full[M[R]],rtol=1e-12,atol=1e-12)
            assert np.allclose(svals,full[sample[R]],rtol=1e-12,atol=1e-12)
            checks[plan]=full
            if plan=='distribution':
                for pos in [0,len(full)//2,len(full)-1]:
                    r=np.flatnonzero(R)[pos]
                    expected=np.sort(np.linalg.norm(X-X[r],axis=1))[[1500,7500,13500]]
                    assert np.allclose(expected,full[pos],rtol=1e-12,atol=1e-12)
            print(seed,rep+1,plan,[(r['arm'],r['verification'],round(r['total_ms'])) for r in fresh[-3:]],flush=True)
        assert np.allclose(checks['scan'],checks['index'],rtol=1e-12,atol=1e-12)
        store(record,dict(trials=fresh,proofs=proofs))
        rows.extend(fresh)
        savecsv(dest/'trials.csv',rows)
    savecsv(dest/'trials.csv',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest',type=Path);p.add_argument('--cpu',type=int)
    args=p.parse_args();run(args.dest,args.cpu)
