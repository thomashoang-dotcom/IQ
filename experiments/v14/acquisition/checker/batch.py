"""Continuous-power post-interview replay. Run from this directory."""
import os,sys,platform,resource,hashlib,csv,json,gzip,time,statistics,base64,argparse
from pathlib import Path
import verifier as v
from verifier import np, lp, weak,validate,quantize,coefficients,accepted,GRID
from ranges import classify
import scipy

DATA=Path('data')
sha=lambda b:hashlib.sha256(b).hexdigest()
hashmask=lambda y:sha(np.packbits(y,bitorder='little').tobytes())
ns=time.perf_counter_ns
ARMS=['single','mixed','without_answers']
N=128
# Cases and masks do not depend on the realized clock.
STEPS=[4,12,36,64,128]
TIMES=[50,100,200,400,800]

def write(path,values):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=values[0].keys())
        w.writeheader()
        w.writerows(values)

def propose(X,mask,history,arm,limit=N):
    tic=ns()
    validate(X)
    assert mask.dtype==bool and mask.shape==(len(X),)
    single=(arm=='single')
    cuts=weak(history,len(X))
    rows=np.arange(len(X)); mean=X.mean(1)
    order=rows[mask][np.argsort(mean[mask],kind='stable')]
    rivals=list(np.argsort(-mean,kind='stable')[:8])
    for col in X.T:
        rivals.extend(np.lexsort((rows,-mean,-col))[:4])
    rivals=np.unique(rivals)
    def lift(ids):
        return np.power(X[ids,:,None],GRID).reshape(len(ids),-1)
    R=lift(rivals)
    if cuts:
        i,j=np.array(cuts).T
        diffs=lift(j)-lift(i)
    else:
        diffs=np.empty((0,R.shape[1]))
    if single: root_r=np.sqrt(X[rivals])
    L=1 if single else len(rivals)
    m=L+len(cuts)
    simplex=np.r_[np.ones(L),np.zeros(len(cuts)+1)][None,:]
    obj=np.r_[np.zeros(m),-1.]
    def matrix(rl):
        lhs=np.vstack((rl,diffs))
        return np.c_[-lhs.T,np.ones(lhs.shape[1])]
    if not single:A=matrix(R)
    levels=[np.unique(col) for col in X.T]
    out=mask.copy(); support=rivals; proofs=[]; ticks=[]; pivots=[]; live={}
    prep=ns()-tic
    search=0
    for pivot in order:
        if not out[pivot]: continue
        pivots.append(int(pivot))
        t=ns()
        if single:
            u=np.argmax((root_r-1.05*np.sqrt(X[pivot])).min(axis=1))
            support=rivals[u:u+1]
            A=matrix(R[u:u+1])
        sol=lp(obj,A_ub=A,b_ub=-1.05*lift([pivot])[0],A_eq=simplex,b_eq=[1.],
               bounds=[(0,None)]*m+[(None,None)])
        proposal=quantize(sol,support)
        search+=ns()-t
        if proposal is not None:
            mix,dual=proposal
            terms=list(coefficients(X,mix,cuts,dual,20))
            if all(accepted(t,x,21,20) for t,x in zip(terms,X[pivot])):
                limits=X[pivot].copy()
                for j,(t,vals) in enumerate(zip(terms,levels)):
                    lo=int(vals.searchsorted(limits[j]))
                    hi=len(vals)
                    while hi>lo+1:
                        mid=(lo+hi)//2
                        if accepted(t,vals[mid],21,20):lo=mid
                        else:hi=mid
                    limits[j]=vals[lo]
                out &= ~(X<=limits).all(axis=1)
                assert not out[pivot]
                proofs.append(dict(step=len(pivots),pivot=int(pivot),mixture=mix,dual=dual,
                                  limits=[x.hex() for x in limits]))
        ticks.append([ns()-tic,search])
        if len(pivots) in STEPS: live[len(pivots)]=hashmask(out)
        if len(pivots)==limit:break
    return dict(arm=arm,preparation=prep,pivots=pivots,proofs=proofs,ticks=ticks,live=live)

def data():
    for n,h in json.loads((DATA/'hashes.json').read_text()).items():
        assert sha((DATA/n).read_bytes())==h
    obs=json.loads((DATA/'histories.json').read_text())
    matrices=dict(np.load(DATA/'matrices.npz',allow_pickle=False))
    assert len(matrices)==28 and len(obs)==55
    for h,X in matrices.items():assert sha(X.tobytes())==h
    return obs,matrices

def save(path,val):
    temp=path.with_suffix('.part')
    temp.write_bytes(gzip.compress(json.dumps(val,separators=(',',':')).encode(),compresslevel=3,mtime=0))
    temp.replace(path)

def load(path):return json.loads(gzip.decompress(path.read_bytes()))

def run(dest,smoke=False):
    dest.mkdir(exist_ok=True,parents=True)
    obs,matrices=data()
    if smoke: obs=obs[:2]
    runid={f:sha(Path(f).read_bytes()) for f in ['batch.py','verifier.py','ranges.py','data/hashes.json']}
    meta=dict(identity=runid,smoke=smoke,steps=STEPS,times=TIMES,arms=ARMS,max_pivots=N,
              host=platform.platform(),processor=next((l.split(':')[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),
              python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,threads=1,
              affinity=sorted(os.sched_getaffinity(0)),wall_clock='perf_counter_ns',repeats=1)
    if (dest/'metadata.json').exists():
        old=json.loads((dest/'metadata.json').read_text())
        assert all(old[k]==m for k,m in meta.items()),'Wrong source, scope or environment. Use a new directory.'
    (dest/'metadata.json').write_text(json.dumps(meta,indent=2))
    warm=obs[0]; X=matrices[warm['matrix']]
    R,_,_=classify(X)
    for a in ARMS:propose(X,R,[] if a=='without_answers' else warm['history'],a,limit=4)
    cache={}
    for h in dict.fromkeys(o['matrix'] for o in obs):
        path=dest/f'range_{h[:16]}.gz'
        if path.exists():
            R,_,_=classify(matrices[h],load(path)['log'])
        else:
            R,log,stats=classify(matrices[h])
            save(path,dict(matrix=h,log=log,stats=stats,mask=hashmask(R)))
        cache[h]=R
        print('range',len(cache),h[:12],R.sum(),flush=True)
    for index,o in enumerate(obs):
        path=dest/f'case_{index:02}.gz'
        if path.exists():continue
        h=o['matrix'];R=cache[h];X=matrices[h]
        j=index%len(ARMS)
        order=ARMS[j:]+ARMS[:j]
        logs=[propose(X,R,[] if a=='without_answers' else o['history'],a) for a in order]
        save(path,dict(case=o['case_id'],logs=logs))
        print(index,o['case_id'],[(a['arm'],len(a['proofs']),int(a['ticks'][-1][0]/1e6)) for a in logs],flush=True)
    meta['process_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (dest/'metadata.json').write_text(json.dumps(meta,indent=2))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--cpu',type=int)
    args=p.parse_args()
    if hasattr(os,'sched_setaffinity'):
        c=args.cpu if args.cpu is not None else min(os.sched_getaffinity(0))
        os.sched_setaffinity(0,{c})
    run(args.dest,args.smoke)
