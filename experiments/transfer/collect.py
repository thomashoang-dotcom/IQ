"""Reproduce the frozen IQ policy-transfer study. No network access required."""
import argparse,hashlib,os,sys,json,platform,concurrent.futures,multiprocessing as mp
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
root=Path(__file__).resolve().parent
lib=root.parent/'v14/acquisition'
sys.path.insert(0,str(lib))
import ablate as base
from ablate import np,iq,sha,dump,save
if not __debug__: raise RuntimeError('Assertions must be enabled')
def digest(p):return sha(p.read_bytes())
def load(p):return json.loads(p.read_text())
design=load(root/'design.json')
assert digest(root/'design.json')=='3852ee78ca106281ebe28e7d22ba1849425dbd28225a03c8f35ff17b05237a78'
assert digest(root/'fixture.json')==design['matrix_sha256']
fixture=load(root/'fixture.json')
manifest=load(lib/'fixtures/manifest.json')
for path,h in manifest['engine_sha256'].items():assert digest(lib/path)==h
assert design['policy_sha256']==digest(lib/'engine/iq_policy.json')
def case(index):
    smoke=index<0
    seed=371221 if smoke else design['seeds'][index//2]
    rng=np.random.default_rng(seed)
    X=rng.random((128,4)) if smoke else np.array(fixture['X'])
    w=rng.dirichlet(np.ones(4))
    p=rng.uniform(.5,1.5,size=4)
    truth='nonlinear' if smoke else design['truths'][index%2]
    if truth=='linear':p=np.ones(4)
    scores=iq.score_values(X,w,p)
    learner=971221 if smoke else 8010000+index//2
    probe=np.random.default_rng(400000+seed).random((512,4))
    m=dict(learner=learner,opening=dict(text=design['opening'],schema=fixture['names']),range_answer=design['range_answer'])
    return X,w,p,scores,probe,m,truth,seed
class Housing(base.Catalog):
    def read_paragraph(self,index):
        return super().read_paragraph(index).replace('Rental listing','Property')
def user(scores):
    def respond(i,j):
        diff=scores[i]-scores[j]
        return 0 if abs(diff)<=1e-12 else int(np.sign(diff))
    return respond
def session(index):
    X,w,p,scores,probe,m,truth,seed=case(index)
    cat=Housing(X,fixture['names'])
    parsed=iq.parse_user_preferences(m['opening']['text'],m['opening']['schema'],backend='template')
    prior=iq._Learner(cat.d,iq.parse_power_range(m['range_answer']),m['learner'],'IQ-Full')
    assert not any(iq.apply_user_preferences(prior,parsed,cat.names).values())
    respond=user(scores)
    names=design['arms']
    start=index%len(names)
    results={}
    for arm in names[start:]+names[:start]:
        b,out,hist=base.run_adaptive(arm,m,cat,respond)
        assert all(y==respond(i,j) for i,j,y in out['transcript'])
        # Legacy archive fields only affect diagnostic comparison. No archive in fresh study.
        data=dict(scores=scores,weights=w,powers=p,tie_order=np.arange(128),transcript=[],archived_empirical=[],
                  archived_point=[],archived_scores=np.zeros_like(scores))
        out=base.evaluate(b,out,hist,probe,data)
        for k in list(out):
            if k.startswith('archive_'):del out[k]
        assert out['charged_turns']==15 and out['comparisons']==14
        out['point_scores']=b['scores'].tolist()
        results[arm]=out
    return dict(index=index,seed=seed,truth=truth,learner=m['learner'],W=w.tolist(),P=p.tolist(),scores=scores.tolist(),results=results)
def compute(job):
    index,folder=job
    target=folder/'cases'/f'i{index:02d}.json'
    check=target.with_suffix('.sha256')
    if target.exists() and check.exists():
        assert digest(target)==check.read_text().strip() and load(target)['index']==index
        return f'Checked checkpoint {index}'
    item=session(index)
    save(target,dump(item))
    save(check,digest(target)+'\n')
    return f'Completed {index}'
def emit(folder):
    hist=[]
    for i in range(len(design['seeds'])*2):
        item=load(folder/'cases'/f'i{i:02d}.json')
        for name in design['arms']:
            hist.append(dict(id=f"s{i:02d}{name[0:2]}",seed=item['seed'],truth=item['truth'],arm=name,
                             history=item['results'][name]['transcript'],scores=item['scores']))
    assert len(set(v['id'] for v in hist))==len(hist)
    save(folder/'interviews.json',json.dumps(hist,separators=(',',':'))+'\n')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--workers',type=int,choices=[1,2],default=2)
    ap.add_argument('--preflight-only',action='store_true')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    d=args.folder
    (d/'cases').mkdir(parents=True,exist_ok=True)
    info=dict(design=digest(root/'design.json'),code=digest(root/'collect.py'),ablate=digest(lib/'ablate.py'),
              python=platform.python_version(),numpy=np.__version__,scipy=base.scipy.__version__,
              threads=1,workers=args.workers,policy=design['policy_sha256'],cpu=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else [])
    env=d/'environment.json'
    if env.exists():
        assert args.resume and load(env)==info, 'Use new folder or resume identical settings.'
    else:
        assert not any((d/'cases').iterdir())
        save(env,dump(info))
    if not (d/'preflight.json').exists():
        save(d/'preflight.json',dump(session(-1)))
    print('Preflight completed',flush=True)
    if args.preflight_only:return
    jobs=[(i,d) for i in range(len(design['seeds'])*2)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        for v in pool.map(compute,jobs):print(v,flush=True)
    emit(d)
if __name__=='__main__':main()
