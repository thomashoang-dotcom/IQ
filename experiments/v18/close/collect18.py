"""Adaptive interventions at the first close comparison. Linux CPU."""
from pathlib import Path
import os,sys,json,platform,time,concurrent.futures as cf,multiprocessing as mp
from unittest.mock import patch
HOME=Path(__file__).resolve().parent
ROOT=HOME.parents[1]
V17=ROOT/'v17/adaptive'
sys.path.insert(0,str(V17))
from inference import (old,base,iq,np,ARMS,read,save,pack,key,sha,inputs,filtered,eligible,
                        reference,Skip,OmitBlank,engine,fresh_case,usable,path,POLICIES)
SCENARIOS=('clean','flip','abstain')

def sources():
    files=[Path(__file__),HOME/'PLAN.md',ROOT/'v16/selector/collect_v16.py',ROOT/'v14/batch/verifier.py',
        ROOT/'v14/nyc/proof/verify.py',ROOT/'v17/branches/search17.py',ROOT/'v17/branches/audit17.py',
        ROOT/'cert23/measured/range.gz',ROOT/'v17/branches/measured/times.csv']
    files+=list((ROOT/'v16/selector/measured/adaptive').glob('*.gz'))
    files+=[V17/(f+'.py') for f in ['interviews','inference','close','zero']]
    files+=[V17/'measured'/f for f in ['cases.csv','secondary_cases.csv','questions.csv']]
    return inputs()|{str(f.relative_to(ROOT)):sha(f.read_bytes()) for f in files}

def trial(idx,arm,scenario):
    X,w,p,scores,probe,m,truth,seed=old.case(idx)
    catalog=old.Housing(X,old.fixture['names'])
    oracle=old.user(scores)
    hit=n=0
    def respond(i,j):
        nonlocal hit,n
        n+=1
        v=oracle(i,j)
        assert v in (-1,1)
        lo,hi=sorted([scores[i],scores[j]])
        if not hit and 1.05*lo>=hi:
            hit=n
            if scenario=='abstain':return 0
            if scenario=='flip':return -v
        return v
    choices=[]
    def record(*args,**kwargs):
        pairs,meta=filtered(*args,**kwargs)
        choices.append(pairs)
        return pairs,meta
    with patch.object(iq,'_Learner',Skip),patch.object(iq,'propose_joint_pairs',record),patch.object(iq,'JointGraphContext',OmitBlank):
        b,o,h=base.run_adaptive(arm,m,catalog,respond)
    assert n==14 and len(choices)==14
    data=dict(scores=scores,weights=w,powers=p,tie_order=np.arange(128),transcript=[],
              archived_empirical=[],archived_point=[],archived_scores=np.zeros_like(scores))
    blank=bool(hit and scenario=='abstain')
    if blank:
        if hit>1:assert h[hit-1]==h[hit-2]
        h=h[:hit-1]+h[hit:]
    o=base.evaluate(b,o,h,probe,data)
    o={k:v for k,v in o.items() if not k.startswith('archive_')}
    if blank:
        assert o['transcript'][hit-1][-1]==0
        o['transcript'][hit-1][-1]=None
        o.update(ties=0,abstentions=1)
    assert o['charged_turns']==15 and not o['ties'] and not o['volunteered']
    o.update(i=idx,seed=seed,truth=truth,learner=m['learner'],scenario=scenario,arm=arm,
             point_scores=b['scores'].tolist(),first=hit,pools=choices)
    ref=reference(idx)[arm]
    prefix=hit-1 if hit else 14
    assert o['transcript'][:prefix]==ref['transcript'][:prefix]
    if hit: assert o['transcript'][prefix][:2]==ref['transcript'][prefix][:2]
    if scenario=='clean' or not hit:
        assert o['transcript']==ref['transcript'] and o['point']['ids']==ref['point']['ids']
        assert o['empirical']['ids']==ref['empirical']['ids']
        assert np.allclose(o['point_scores'],ref['point_scores'],atol=1e-10,rtol=0)
    return o

def task(job):
    i,out=job
    f=path(out,i)
    if f.exists():
        rec=read(f)
        assert len(rec)==9 and all(o['i']==i for o in rec)
        return
    slots=[(arm,s) for arm in ARMS for s in SCENARIOS]
    j=i%9
    rec=[trial(i,arm,s) for arm,s in slots[j:]+slots[:j]]
    save(f,pack(rec))

def stream(out):
    for i in range(36):
        for rec in read(path(out,i)):
            yield rec

def histories(out):return {key(usable(r)):usable(r) for r in stream(out)}

def generate(out,workers):
    assert 1<=workers<=3
    out.mkdir(exist_ok=True,parents=True)
    metadata=dict(plan=(HOME/'PLAN.md').read_text(),sources=sources(),workers=workers,threads=1,
                  python=sys.version,numpy=np.__version__,scipy=base.scipy.__version__,platform=platform.platform(),
                  affinity=sorted(os.sched_getaffinity(0)),
                  cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')))
    f=out/'design.json'
    b=json.dumps(metadata,sort_keys=True,indent=1).encode()
    if f.exists():assert f.read_bytes()==b,'Changed code, inputs or runtime. Choose a new destination.'
    else:
        if list(out.iterdir()):raise ValueError('Choose a fresh output directory.')
        save(f,b)
    for arm in ARMS:trial(0,arm,'clean')
    print('Preflight matched clean transcripts, scores and empirical outputs.',flush=True)
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        start=time.perf_counter()
        for n,_ in enumerate(pool.map(task,[(i,out) for i in range(36)]),1):
            if n==1 or n%3==0:print('profiles',n,round(time.perf_counter()-start,2),flush=True)
    jobs=[(j,k,h,out) for j,(k,h) in enumerate(histories(out).items())]
    print('distinct signed histories',len(jobs),flush=True)
    with cf.ProcessPoolExecutor(max_workers=workers,initializer=engine.initialize,initargs=(old.fixture['X'],),
                                mp_context=mp.get_context('spawn')) as pool:
        start=time.perf_counter()
        for n,_ in enumerate(pool.map(fresh_case,jobs),1):
            if n==1 or n%10==0 or n==len(jobs):print('paired checks',n,round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':generate(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
