"""Regenerate the last eleven pairs after one preassigned early response change."""
from pathlib import Path
from unittest.mock import patch
import os,sys,time,platform,json,concurrent.futures as cf,multiprocessing as mp
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'v16/selector'))
from collect_v16 import old,base,iq,filtered,eligible,read,pack,save,key,sha,np,ARMS,inputs
VARIANTS=('flip','abstain')
PLAN=dict(dataset='NYC 2023, frozen 128 sales',profiles=36,arms=ARMS,
    scenarios=VARIANTS,intervention='at comparison 3 only. Keep the pair charged and unavailable, then adapt normally through comparison 14. No new volunteered evidence.',
    omitted='No fit or feedback update on abstention. The unused tie code is only a transport token, removed from all later packets and evidence.',
    original='filtered adaptive v16 interviews, 80 optimization iterations, same seeds and pairing',range=[.5,1.5],epsilon=.05,
    budget='one range and 14 comparisons including the intervention',oracle='truthful except comparison 3',
    diagnostic='Each question close if 1.05 times lower oracle score reaches higher score within the pair.')
def reference(index):
    rec=read(ROOT/'v16/selector/measured/adaptive'/f'i{index:02}.json.gz')
    result={r['arm']:r for r in rec['records'] if r['cap']==80}
    assert len(result)==3
    return result

class Skip(base.MoreSteps):
    def observe(self,x,y,answer):
        # The simulated oracle returns no ties. A blank is sent internally as zero.
        if answer!=0:return super().observe(x,y,answer)
class OmitBlank(iq.JointGraphContext):
    def packet(self,learner,history,*args):
        return super().packet(learner,[r for r in history if r['choice']!=0],*args)

def trial(idx,arm,scenario):
    X,w,p,scores,probe,m,truth,seed=old.case(idx)
    catalog=old.Housing(X,old.fixture['names'])
    oracle=old.user(scores)
    n=0
    def respond(i,j):
        nonlocal n
        n+=1
        v=oracle(i,j)
        assert v in (-1,1)
        if n==3 and scenario=='abstain':return 0
        if n==3 and scenario=='flip':return -v
        return v
    with patch.object(iq,'_Learner',Skip),patch.object(iq,'propose_joint_pairs',filtered),patch.object(iq,'JointGraphContext',OmitBlank):
        b,o,h=base.run_adaptive(arm,m,catalog,respond)
    assert n==14
    data=dict(scores=scores,weights=w,powers=p,tie_order=np.arange(128),transcript=[],
              archived_empirical=[],archived_point=[],archived_scores=np.zeros_like(scores))
    if scenario=='abstain':
        assert h[2]==h[1]
        h=h[:2]+h[3:]
    o=base.evaluate(b,o,h,probe,data)
    o={k:v for k,v in o.items() if not k.startswith('archive_')}
    if scenario=='abstain':
        assert o['transcript'][2][-1]==0
        o['transcript'][2][-1]=None
        o.update(ties=0,abstentions=1)
    assert o['charged_turns']==15 and not o['ties'] and not o['volunteered']
    o.update(i=idx,seed=seed,truth=truth,learner=m['learner'],scenario=scenario,arm=arm,point_scores=b['scores'].tolist())
    ref=reference(idx)[arm]
    assert o['transcript'][:2]==ref['transcript'][:2] and o['transcript'][2][:2]==ref['transcript'][2][:2]
    if scenario=='clean':
        assert o['transcript']==ref['transcript'] and o['point']['ids']==ref['point']['ids']
    return o
def path(d,i):return d/'interviews'/f'i{i:02}.json.gz'
def case(job):
    i,d=job
    target=path(d,i)
    if target.exists():
        r=read(target)
        assert len(r)==6 and all(o['i']==i for o in r)
        return
    order=[(a,s) for a in ARMS for s in VARIANTS]
    k=i%len(order)
    records=[trial(i,a,s) for a,s in order[k:]+order[:k]]
    save(target,pack(records))
def generate(out,workers):
    out.mkdir(parents=True,exist_ok=True)
    files=inputs()
    files.update({str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in [Path(__file__),ROOT/'v16/selector/collect_v16.py',*sorted((ROOT/'v16/selector/measured/adaptive').glob('*.gz'))]})
    rec=dict(plan=PLAN,sources=files,python=platform.python_version(),numpy=np.__version__,scipy=base.scipy.__version__,workers=workers,
             logical_cpus=sorted(os.sched_getaffinity(0)),threads=1)
    file=out/'design.json'
    raw=(json.dumps(rec,indent=1,sort_keys=True)+'\n').encode()
    if file.exists():assert raw==file.read_bytes()
    else:save(file,raw)
    for arm in ARMS:trial(0,arm,'clean')
    print('Clean parity preflight passed',flush=True)
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        started=time.perf_counter()
        for i,_ in enumerate(pool.map(case,[(i,out) for i in range(36)]),1):
            print(i,round(time.perf_counter()-started,2),flush=True)
if __name__=='__main__':generate(Path(sys.argv[1]),int(sys.argv[2]))
