"""One of 36 fixed NYC23 prefixes. Regenerate a 32-pair pool and audit both possible replies.
Run unoptimized Python with the pinned environment from IQ. No network, no new users.
"""
import argparse, csv, gzip, hashlib, json, math, os, subprocess, sys
import time, multiprocessing as mp
from pathlib import Path
from unittest.mock import patch
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
if not __debug__: raise RuntimeError("Enable assertions")
ap=argparse.ArgumentParser()
ap.add_argument('repo',type=Path)
ap.add_argument('directory',type=Path)
ap.add_argument('--case',type=int,choices=range(36),default=0)
ap.add_argument('--run',action='store_true',help='Regenerate proofs in a fresh directory. Default replays existing ledgers.')
ap.add_argument('--workers',type=int,choices=[1,2,3,4], default=1)
a=ap.parse_args()
exp=a.repo.resolve()/'experiments'
path=a.directory.resolve()
path.mkdir(parents=True,exist_ok=True)
if a.run and any(path.iterdir()): raise SystemExit('Choose a fresh directory.')
sys.path.insert(0,str(exp/'v16/selector'))
import collect_v16 as sel
from collect_v16 import iq,old,np,base
X,w,p,scores,_,m,truth,seed=old.case(a.case)
assert seed==912001+a.case//2 and truth==('linear','nonlinear')[a.case%2]
cat=old.Housing(X,old.fixture['names'])
history=sel.read(exp/f'v16/selector/measured/adaptive/i{a.case:02d}.json.gz')
profile,=[z for z in history['records'] if z['arm']=='entropy' and z['cap']==80]
# Teacher-force just the recorded binary replies to reconstruct the same state.
# No hidden test profile or labels reach the pool, the policy or the verifier.
H=profile['transcript']
assert len(H)==14 and all(y in (-1,1) for i,j,y in H)
frozen={}
def pool(catalog,learner,asked,rng,**kwargs):
    pairs,cache=sel.filtered(catalog,learner,asked,rng,**kwargs)
    if len(asked)==13:
        F=iq.joint_question_features(catalog,learner,pairs,1/15.,point_scores=cache)
        frozen.update(pairs=pairs,F=F)
    return pairs,cache
reply_iter=iter(H)
def respond(i,j):
    left,right,y=next(reply_iter)
    assert (i,j)==(left,right)
    return y
with patch.object(iq,'_Learner',base.MoreSteps),patch.object(iq,'propose_joint_pairs',pool):
    _,o,_=base.run_adaptive('entropy',m,cat,respond)
assert o['transcript']==H and o['graph']=='connected_components_fallback_not_Leiden'
pairs,F=frozen['pairs'],frozen['F']
checkpoint=exp/'v14/acquisition/engine/iq_policy.json'
logits=F@np.array(json.loads(checkpoint.read_text())['weights'])
ent=int(np.argmax(F[:,1]))
rl=int(np.argmax(logits))
assert len(pairs)==32 and list(pairs[ent])==H[-1][:2]
prefix=[[i,j] if y==1 else [j,i] for i,j,y in H[:13]]
def data(tail):return dict(X=X.tolist(),answers=prefix+tail,trusted=True,epsilon=.05,interval=[.5,1.5])
# Start a fresh child for every call. Keep numerical libraries resident and single-threaded.
sys.path.insert(0,str(exp/'v20/solver'))
import solve
def check(tag_and_tail):
    tag,tail=tag_and_tail
    request=data(tail)
    f=path/(tag+'.json')
    pf=path/(tag+'.gz')
    if a.run:f.write_text(json.dumps(request,separators=(',',':'))+'\n')
    else:assert json.loads(f.read_text())==request
    t0=time.process_time_ns()
    if a.run:
        out,rec=solve.checked(request)
        elapsed=time.process_time_ns()-t0
        solve.m.v.s.write(pf,rec)
    else:
        rec=solve.m.v.check.load(pf)
        out=solve.replay(request,rec)
        elapsed=time.process_time_ns()-t0
    out.update(plan=rec['arm'],row_lp=rec.get('tests',0),cpu_ns=elapsed)
    assert out['plan']=='omit_share' and out['status'] in ('exact','outer'),out
    print(tag,out['status'],len(out['witnessed']),len(out['retained']),out['row_lp'],flush=True)
    return tag,out
jobs=[('prefix',[])]+[(f'{k:02d}{s}',[list(pair)]) for k,ab in enumerate(pairs) for s,pair in (('a',ab),('b',ab[::-1]))]
with mp.get_context('fork').Pool(a.workers,maxtasksperchild=1) as pool:
    result=dict(pool.map(check,jobs,chunksize=1))
if a.run:
    (path/'cpu_ns.json').write_text(json.dumps({k:r['cpu_ns'] for k,r in result.items()})+'\n')
def bounds(k):
    y,z=(result[f'{k:02d}{s}'] for s in 'ab')
    sub=lambda r,l:set(r[l])
    before=result['prefix']
    assert sub(y,'witnessed')|sub(z,'witnessed')<=sub(before,'retained')
    assert sub(before,'witnessed')<=sub(y,'retained')|sub(z,'retained')
    return (max(len(r['witnessed']) for r in (y,z)),max(len(r['retained']) for r in (y,z)))
intervals=[bounds(k) for k in range(len(pairs))]
print('prefix, entropy, reinforce, pool optimum bounds',len(result['prefix']['retained']),ent,intervals[ent],rl,intervals[rl],list(map(min,zip(*intervals))))
rows=[]
for k,(i,j) in enumerate(pairs):
    children=[result[f'{k:02d}{s}'] for s in 'ab']
    rows.append(dict(index=k,i=i,j=j,entropy=float(F[k,1]),logit=float(logits[k]),entropy_pick=k==ent,rl_pick=k==rl,
                     A_rows=len(children[0]['retained']),B_rows=len(children[1]['retained']),
                     unresolved=sum(len(r['unresolved']) for r in children),lower=intervals[k][0],upper=intervals[k][1],
                     row_LPs=sum(r['row_lp'] for r in children)))
if a.run:
    with open(path/'pairs.csv','w',newline='') as stream:
        wr=csv.DictWriter(stream,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
else:
    with open(path/'pairs.csv') as stream: assert list(csv.DictReader(stream))==[{k:str(v) for k,v in row.items()} for row in rows]
