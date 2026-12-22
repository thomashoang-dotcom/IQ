"""Replicate fixed and adaptive NYC interviews with filtered proposals and two caps."""
import os,sys,json,hashlib,gzip,platform,concurrent.futures,multiprocessing as mp,time
from pathlib import Path
from unittest.mock import patch
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
if not __debug__: raise RuntimeError('Run with assertions enabled')
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
sys.path[:0]=[str(BASE/'transfer'),str(BASE/'cert23')]
import collect as old
from collect import iq,np,base
import verify23 as ver
from utility_compare import joint_policy as jp
ARMS=('random','reinforce','entropy')
CAPS=(12,80)
DESIGN=dict(sample='all 18 NYC 2023 weight blocks, both truth families', seeds=old.design['seeds'],
            selectors=ARMS,ensemble_steps=CAPS,main_steps=80,epsilon=.05,range=[.5,1.5],
            phase_order=['fixed','adaptive','certify'],budget='one range plus 14 binary comparisons',
            primary='paired exact or outer sizes, coverage and change of final optimizer convergence',
            opportunities='v15 acquisition plus reject equal and all-coordinate strict wins with minimum feature margin above 1e-7',
            graph='same as original template protocol',certifier='ceiling_low through refinement, one timed solve per distinct adaptive history')
def sha(b):return hashlib.sha256(b).hexdigest()
def save(f,b):
    f.parent.mkdir(exist_ok=True,parents=True)
    temp=f.with_suffix('.partial')
    temp.write_bytes(b)
    temp.replace(f)
def pack(obj):
    return gzip.compress(json.dumps(obj,separators=(',',':'),allow_nan=False,default=lambda z:z.item()).encode(),compresslevel=5,mtime=0)
def read(f):return json.loads(gzip.decompress(f.read_bytes()))
def baseline(i):return old.load(BASE/'transfer'/'cases'/f'i{i:02}.json')
def key(h):return sha(json.dumps(h,separators=(',',':')).encode())
def eligible(x,y):
    # For p >= 1, x^p-y^p >= (x-y)^1.5. For p < 1 the derivative is at least .5.
    d=x-y
    return bool(np.any(d) and not (np.all(d>1e-7) or np.all(d< -1e-7)))

def filtered(catalog,learner,asked,rng,pool_size=32,*,return_scores=False,acquisition_items=256):
    """Original bounded proposal, checking eligibility before insertion, including fallback."""
    X=jp._raw_values(catalog)
    n=len(X)
    probes=np.sort(rng.choice(n,size=min(acquisition_items,n),replace=False))
    scores=np.asarray(learner.predict(X[probes]),dtype=float)
    assert scores.shape==(len(probes),) and np.isfinite(scores).all()
    fav=probes[np.argsort(scores,kind='stable')[-min(12,len(probes)):]]
    particles=np.asarray(learner.predict_particles(X[probes]),dtype=float)
    assert particles.ndim==2 and particles.shape[1]==len(probes) and np.isfinite(particles).all()
    if len(particles):fav=np.unique(np.r_[fav,probes[np.argmax(particles,axis=1)]])
    seen={tuple(sorted(pair)) for pair in asked}
    choices=set()
    for _ in range(pool_size*12):
        i=int(rng.choice(fav)) if rng.random()<.75 else int(rng.choice(probes))
        j=int(rng.choice(probes))
        pair=tuple(sorted((i,j)))
        if i!=j and pair not in seen and eligible(X[i],X[j]):choices.add(pair)
        if len(choices)>=pool_size:break
    if not choices:
        for k,i in enumerate(probes):
            for j in probes[k+1:]:
                if (i,j) not in seen and eligible(X[i],X[j]):
                    choices.add((int(i),int(j)))
                    break
            if choices:break
    pairs=sorted(choices)
    cache=dict(indices=probes,point_scores=scores,n_catalog=n,scope='bounded_catalog_pool',maximum_items=acquisition_items)
    return (pairs,cache) if return_scores else pairs

def run_case(a):
    stage,i,path=a
    f=path/stage/f'i{i:02}.json.gz'
    if f.exists():
        r=read(f)
        assert r['stage']==stage and r['i']==i and len(r['records'])==6
        return i
    X,w,p,scores,probe,m,truth,seed=old.case(i)
    cat=old.Housing(X,old.fixture['names'])
    respond=old.user(scores)
    reference=baseline(i)
    assert np.allclose(scores,reference['scores'],rtol=0,atol=1e-12)
    data=dict(scores=scores,weights=w,powers=p,tie_order=np.arange(128),transcript=[],archived_empirical=[],
              archived_point=[],archived_scores=np.zeros_like(scores))
    order=[(arm,cap) for arm in ARMS for cap in CAPS]
    r=i%len(order)
    records=[]
    for arm,cap in order[r:]+order[:r]:
        hist0=reference['results'][arm]['transcript']
        if stage=='fixed':
            b,o,h,_=base.replay(m,cat,hist0,cap)
        else:
            cls=base.MoreSteps if cap==80 else iq._Learner
            with patch.object(iq,'_Learner',cls),patch.object(iq,'propose_joint_pairs',filtered):
                b,o,h=base.run_adaptive(arm,m,cat,respond)
            assert all(eligible(X[j],X[k]) for j,k,v in o['transcript'])
        assert all(v==respond(j,k) for j,k,v in o['transcript'])
        o=base.evaluate(b,o,h,probe,data)
        o={k:v for k,v in o.items() if not k.startswith('archive_')}
        assert o['charged_turns']==15 and o['volunteered']==0 and not o['ties']
        o.update(arm=arm,cap=cap,changed=o['transcript']!=hist0,point_scores=b['scores'].tolist())
        records.append(o)
    save(f,pack(dict(i=i,stage=stage,seed=seed,truth=truth,learner=m['learner'],records=records)))
    return i
def transcripts(path):
    return {key(r['transcript']):r['transcript'] for i in range(36)
            for r in read(path/'adaptive'/f'i{i:02}.json.gz')['records']}
def prep():
    X=old.fixture['X']
    c,cx,rec,t=ver.prepare(X)
    return X,c,cx,rec,t,ver.bounds(X)
certcache=None
def certify(a):
    global certcache
    tag,h,path=a
    f=path/'proofs'/(tag+'.json.gz')
    if f.exists():
        assert read(f)['transcript']==h
        return tag
    if certcache is None:certcache=prep()
    X,c,cx,rec,secs,V=certcache
    obj=ver.solve(c,cx,h,tag[:10],'ceiling_low')
    out=dict(transcript=h,record=obj,prep_seconds=secs)
    ready=pack(out)
    live,seen,_,_=ver.audit(X,V,cx,rec['pre'],h,'ceiling_low',json.loads(gzip.decompress(ready))['record'])
    assert seen<=live
    save(f,ready)
    return tag

def inputs():
    names=['transfer/collect.py','transfer/design.json','transfer/fixture.json','transfer/interviews.json',
           'v14/acquisition/ablate.py','v14/acquisition/engine/iq_policy.json','v14/acquisition/fixtures/manifest.json',
           'cert23/verify23.py']+['v14/nyc/'+n+'.py' for n in ('search','check','finish','finish_check')]
    names+=['transfer/cases/i%02d.json'%i for i in range(36)]
    return {n:sha((BASE/n).read_bytes()) for n in names}
def generate(path,workers):
    if not 1<=workers<=3:raise ValueError('Use one to three workers')
    path.mkdir(parents=True,exist_ok=True)
    manifest=path/'environment.json'
    info=dict(design=DESIGN,engine_sha256=sha(Path(__file__).read_bytes()),inputs=inputs(),
              python=platform.python_version(),numpy=np.__version__,scipy=base.scipy.__version__,
              workers=workers,threads=1,affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else [])
    b=(json.dumps(info,indent=2)+'\n').encode()
    if manifest.exists():assert manifest.read_bytes()==b,'Changed experiment identity. Choose a new directory.'
    else:
        if any(path.iterdir()):raise ValueError('Nonempty directory without matching run identity')
        save(manifest,b)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for phase in ('fixed','adaptive','certify'):
            t=time.perf_counter()
            if phase=='certify':
                jobs=[(k,v,path) for k,v in transcripts(path).items()]
                fn=certify
            else:
                jobs=[(phase,i,path) for i in range(36)]
                fn=run_case
            for i,_ in enumerate(pool.map(fn,jobs),1):
                if i==1 or i%6==0 or i==len(jobs):
                    print(phase,i,'/',len(jobs),'%.2fs'%(time.perf_counter()-t),flush=True)
if __name__=='__main__':generate(Path(sys.argv[1]),int(sys.argv[2]))
