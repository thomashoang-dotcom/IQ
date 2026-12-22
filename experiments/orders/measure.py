"""Frozen rental study. Verification uses only visible matrices, checked range masks and choices."""
import argparse,hashlib,os,sys,json,platform,time,resource
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
here=Path(__file__).resolve().parent
base=here.parent/'v14'/'batch'
sys.path.insert(0,str(base))
import batch as b
from batch import np, lp, weak, validate, quantize, coefficients, accepted, GRID, ns, hashmask
b.DATA=base/'data'
plan=json.loads((here/'protocol.json').read_text())
arms=plan['conditions']
steps=plan['attempts']
reps=plan['repeat_count']
if not __debug__: raise RuntimeError('Use Python with assertions enabled.')
def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def identity():
    return {p:digest(here/p) for p in ['protocol.json','measure.py','../v14/batch/batch.py','../v14/batch/verifier.py','../v14/batch/ranges.py','../v14/batch/data/hashes.json']}
def range_for(X,h):
    log=b.load(base/'results'/('range_'+h[:16]+'.gz'))
    R,_,_=b.classify(X,log['log'])
    assert log['matrix']==h and hashmask(R)==log['mask'] and R.sum()==log['stats']['kept']
    return R
def schedule(i,j):
    k=(i+j)%len(arms)
    return arms[k:]+arms[:k]
def search(X,mask,history,arm,cap):
    tic=ns()
    validate(X)
    assert mask.dtype==bool and mask.shape==(len(X),) and arm in arms
    expand=arm.startswith('box')
    cuts=weak(history,len(X))
    rows=np.arange(len(X))
    mean=X.mean(1)
    order=rows[mask][np.argsort(mean[mask],kind='stable')]
    if arm.endswith('down'):order=order[::-1]
    rivals=list(np.argsort(-mean,kind='stable')[:8])
    for col in X.T:rivals.extend(np.lexsort((rows,-mean,-col))[:4])
    rivals=np.unique(rivals)
    def lift(ids):
        return np.power(X[ids,:,None],GRID).reshape(len(ids),-1)
    i,j=np.array(cuts).T
    lhs=np.vstack((lift(rivals),lift(j)-lift(i)))
    A=np.c_[-lhs.T,np.ones(lhs.shape[1])]
    L=len(rivals)
    m=L+len(cuts)
    simplex=np.r_[np.ones(L),np.zeros(len(cuts)+1)][None,:]
    obj=np.r_[np.zeros(m),-1.]
    levels=[np.unique(col) for col in X.T] if expand else None
    out=mask.copy()
    proofs=[];ticks=[];pivots=[];live={}
    prep=ns()-tic
    solver=0
    for pivot in order:
        if not out[pivot]:continue
        pivots.append(int(pivot))
        t=ns()
        sol=lp(obj,A_ub=A,b_ub=-1.05*lift([pivot])[0],A_eq=simplex,b_eq=[1.],
               bounds=[(0,None)]*m+[(None,None)])
        proposal=quantize(sol,rivals)
        solver+=ns()-t
        if proposal is not None:
            mix,dual=proposal
            terms=list(coefficients(X,mix,cuts,dual,20))
            if all(accepted(t,x,21,20) for t,x in zip(terms,X[pivot])):
                limits=X[pivot].copy()
                if expand:
                    for j,(term,vals) in enumerate(zip(terms,levels)):
                        lo=int(vals.searchsorted(limits[j]))
                        hi=len(vals)
                        while hi>lo+1:
                            mid=(lo+hi)//2
                            if accepted(term,vals[mid],21,20):lo=mid
                            else:hi=mid
                        limits[j]=vals[lo]
                out &= ~(X<=limits).all(axis=1)
                assert not out[pivot]
                proofs.append(dict(step=len(pivots),pivot=int(pivot),mixture=mix,dual=dual,
                                   limits=[z.hex() for z in limits]))
        ticks.append([ns()-tic,solver])
        if len(pivots) in steps: live[str(len(pivots))]=hashmask(out)
        if len(pivots)==cap:break
    return dict(arm=arm,setup=prep,pivots=pivots,proofs=proofs,ticks=ticks,live=live,mask=hashmask(out))
def worker(args):
    path,idx,ncpu,cpu,smoke,key=args
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{cpu})
    allobs,mats=b.data()
    fixture=allobs[0]
    assert fixture['city']=='Controlled'
    X=mats[fixture['matrix']]
    R=range_for(X,fixture['matrix'])
    for arm in arms: search(X,R,fixture['history'],arm,4)
    obs=allobs[1:]; assert len(obs)==54
    if smoke:obs=obs[:1]
    cache={}
    for i in range(idx,len(obs),ncpu):
        o=obs[i]
        name=o['case_id'];h=o['matrix']
        f=path/f'case_{i:02d}.json.gz'
        if f.exists():
            old=b.load(f)
            assert old['name']==name and old['key']==key
            continue
        X=mats[h]
        if h not in cache:cache[h]=range_for(X,h)
        R=cache[h]
        runs={};order=[]
        for rep in range(reps):
            order.append(schedule(i,rep))
            for arm in order[-1]:
                ret=search(X,R,o['history'],arm,max(steps))
                clock=dict(setup=ret.pop('setup'),ticks=ret.pop('ticks'))
                if not rep:runs[arm]=dict(path=ret,trials=[])
                assert ret==runs[arm]['path']
                runs[arm]['trials'].append(clock)
        b.save(f,dict(name=name,key=key,cpu=cpu,order=order,results=runs))
        print('Finished',i,name,flush=True)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--cpus',nargs='+',type=int)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    cpus=args.cpus or sorted(os.sched_getaffinity(0))[:2]
    assert 1<=len(cpus)<=2 and len(set(cpus))==len(cpus)
    dest=args.out.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    meta=dict(identity=identity(),cpu_ids=cpus,threads=1,smoke=args.smoke,python=platform.python_version(),
              platform=platform.platform(),scipy=b.scipy.__version__,numpy=np.__version__,clock='perf_counter_ns',
              processor=next((l.split(':')[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'))
    key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    meta['key']=key
    f=dest/'manifest.json'
    if f.exists():assert json.loads(f.read_text())==meta,'Run identity changed'
    f.write_text(json.dumps(meta,indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=len(cpus),mp_context=get_context('spawn')) as pool:
        rss=list(pool.map(worker,[(dest,i,len(cpus),cpu,args.smoke,key) for i,cpu in enumerate(cpus)]))
    print('Peak process RSS, KiB',rss)
if __name__=='__main__':main()
