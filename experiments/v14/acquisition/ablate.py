"""Serial adaptive IQ selection study and optimizer intervention on frozen transcripts."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import argparse,hashlib,json,platform,sys,time
from pathlib import Path

from unittest.mock import patch
import numpy as np
import scipy,threadpoolctl

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'engine'))
import iq_engine as iq
from utility_compare.joint_policy import FEATURE_NAMES

assert FEATURE_NAMES[1]=='predictive_entropy' and FEATURE_NAMES[3]=='joint_utility_spread'
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(path,text):
    new=path.with_suffix('.tmp')
    new.write_text(text)
    new.replace(path)

def dump(x):
    return json.dumps(x,default=lambda z:z.item(),allow_nan=False,indent=2)+'\n'

class Catalog:
    def __init__(self,x,names):
        self.X=x
        self.names=self.attribute_names=tuple(names)
        self.n,self.d=x.shape
        self.ids=tuple(map(str,range(self.n)))
    def row(self,index):
        return self.X[index].copy()
    def read_paragraph(self,index):
        facts='; '.join(f'{name}={float(value)!r}' for name,value in zip(self.names,self.X[index]))
        return f'Rental listing T{index} has the normalized model inputs {facts}. Higher values are better.'

class MoreSteps(iq._Learner):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.ensemble_steps=80

def selection(name,seed):
    rng=np.random.default_rng(seed+47001)
    class Selector(iq.JointQuestionPolicy):
        def choose(self,features,stochastic=False):
            if name=='random':
                p=np.full(len(features),1/len(features))
                return int(rng.integers(len(features))),None,p
            col={'entropy':1,'gap_sd':3}[name]
            k=int(np.argmax(features[:,col]))
            p=np.zeros(len(features))
            p[k]=1
            return k,None,p
    return Selector if name in ('random','entropy','gap_sd') else iq.JointQuestionPolicy

def near(y):
    return 1.05*y>=y.max()-1e-12

def metrics(t,m):
    tp=int((t&m).sum())
    return dict(ids=np.flatnonzero(m).tolist(),size=int(m.sum()),tp=tp,misses=int(t.sum())-tp,
                full=bool(tp==t.sum()),precision=tp/m.sum(),recall=tp/t.sum(),f1=2*tp/(m.sum()+t.sum()),
                fraction=m.mean())

def run_adaptive(name,m,cat,respond):
    learner=MoreSteps if name=='reinforce80' else iq._Learner
    with patch.object(iq,'JointQuestionPolicy',selection(name,m['learner'])),patch.object(iq,'_Learner',learner):
        a=iq.run_iq(cat,respond,checkpoint=root/'engine'/'iq_policy.json',seed=m['learner'],
                    opening_text=m['opening']['text'],opening_schema=m['opening']['schema'],
                    range_answer=m['range_answer'],budgets=(15,),certify=False)
    b=a['snapshots'][15]
    trans=[r['pair']+[r['choice']] for r in a['history']]
    assert len(trans)==len(set(tuple(sorted(p[:2])) for p in trans))==14
    out=dict(transcript=trans,point_seconds=b['online_seconds'],empirical_seconds=b['empirical_seconds'],
             fit_seconds=b['stage_times']['fitting_seconds'],acquisition_seconds=b['stage_times']['acquisition_seconds'],
             fallback_count=a['diagnostics']['wording_fallback_count'],stage_times=b['stage_times'],
             summary_seconds=a['diagnostics']['native_seconds']-b['online_seconds']-b['empirical_seconds'],
             graph=a['diagnostics']['graph'].get('community_backend'))
    return b,out,[r['fit'] for r in a['history']]

def replay(m,cat,trans,budget):
    state=iq._Learner(cat.d,iq.parse_power_range(m['range_answer']),m['learner'],'IQ-Full')
    state.ensemble_steps=budget
    parsed=iq.parse_user_preferences(m['opening']['text'],m['opening']['schema'],backend='template')
    assert not any(iq.apply_user_preferences(state,parsed,cat.names).values())
    t0=time.perf_counter()
    state.fit()
    hist=[]
    for i,j,y in trans:
        state.observe(cat.X[i],cat.X[j],y)
        hist.append(state.last_fit)
    ftime=time.perf_counter()-t0
    if not trans:
        assert np.allclose(state.weights,1/cat.d) and np.allclose(state.powers,1.)
    part=state.predict_particles(cat.X)
    assert part.shape==(8,cat.n)
    empirical=iq.empirical_joint_membership(cat.X,state,.05,include_envelope=False)
    b=dict(scores=state.predict(cat.X),weights=state.weights,powers=state.powers,
           empirical_selected=empirical['selected'])
    return b,dict(transcript=trans,fit_seconds=ftime,score_sd=part.std(axis=0).mean()),hist,part

def evaluate(b,out,hist,probe,x):
    truth=x['scores']
    y=b['scores']
    tick=time.perf_counter()
    pt=near(y)
    _=np.flatnonzero(pt).tolist()
    classification=time.perf_counter()-tick
    if 'point_seconds' in out:
        out.update(decision_seconds=classification,point_online_seconds=out['point_seconds']+classification,
                   empirical_online_seconds=out['point_seconds']+out['empirical_seconds'])
    comparisons=len(out['transcript'])
    out.update(comparisons=comparisons,charged_turns=comparisons+1,range_questions=1,abstentions=0,
               ties=sum(y0==0 for _,_,y0 in out['transcript']),volunteered=0,
               w=b['weights'].tolist(),p=b['powers'].tolist())
    t=near(truth)
    emp=np.asarray(b['empirical_selected'])
    assert emp.dtype.kind=='b' and np.all(~pt|emp)
    w,u=b['weights'],b['powers']
    resid=iq.score_values(probe,w,u)-iq.score_values(probe,x['weights'],x['powers'])
    top=np.lexsort((x['tie_order'],-y))[0]
    fits=[dict(point_ok=r['point_optimizer_converged'],nonconverged=r['ensemble_nonconverged'],
               mean_iter=np.mean([e['iterations'] for e in r['ensemble']]),
               mean_objective=np.mean([e['objective'] for e in r['ensemble']]),
               mean_grad_norm=np.mean([e['gradient_norm'] for e in r['ensemble']])) for r in hist]
    out.update(top1_hit=t[top],top1_exact=bool(truth[top]>=truth.max()-1e-12),
               regret=(truth.max()-truth[top])/truth.max(),point=metrics(t,pt),empirical=metrics(t,emp),
               target_size=int(t.sum()),weight_l1=np.abs(w-x['weights']).sum(),
               power_rmse=np.sqrt(np.mean((u-x['powers'])**2)),probe_rmse=np.sqrt(np.mean(resid**2)),
               fits=fits,point_fail=sum(not r['point_ok'] for r in fits),
               ensemble_fail=sum(r['nonconverged'] for r in fits),last_fail=fits[-1]['nonconverged'] if fits else None,
               score_digest=sha(np.asarray(y,dtype='<f8').tobytes()),
               archive_transcript=np.array_equal(out['transcript'],x['transcript']),
               archive_empirical=np.array_equal(emp,x['archived_empirical']),
               archive_point=np.array_equal(pt,x['archived_point']),
               archive_score_error=np.max(abs(y-x['archived_scores'])))
    return out

def run(m,idx):
    s=m['case']
    path=root/'fixtures'/(s['case_id']+'.npz')
    assert sha(path.read_bytes())==m['fixture_sha256']
    with np.load(path,allow_pickle=False) as data:
        x=dict(data)
    truth=x['scores']
    def respond(i,j):
        diff=truth[i]-truth[j]
        return 0 if abs(diff)<=1e-12 else int(np.sign(diff))
    cat=Catalog(x['features'],m['names'])
    assert np.allclose(truth,iq.score_values(cat.X,x['weights'],x['powers']),atol=1e-12,rtol=0)
    msg=json.dumps(('holdout-IQ5',s['city'],s['seed'],s['d']),separators=(',',':')).encode()
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(msg).digest()[:4],'little'))
    probe=rng.random((512,s['d']))
    results={}
    names=['reinforce','random','entropy','gap_sd','reinforce80']
    start=idx%len(names)
    for name in names[start:]+names[:start]:
        b,out,hist=run_adaptive(name,m,cat,respond)
        results[name]=evaluate(b,out,hist,probe,x)
    trans=x['transcript'].tolist()
    assert all(y==respond(i,j) for i,j,y in trans)
    b,out,hist,_=replay(m,cat,[],12)
    results['prior']=evaluate(b,out,hist,probe,x)
    parts={}
    for budget in ([12,80] if idx%2==0 else [80,12]):
        b,out,hist,parts[budget]=replay(m,cat,trans,budget)
        results['fixed'+str(budget)]=evaluate(b,out,hist,probe,x)
    assert results['fixed12']['score_digest']==results['fixed80']['score_digest']
    a,e=parts[12],parts[80]
    return dict(case=s,arms=results,member_score_rmse=np.sqrt(np.mean((e-a)**2)),
                member_score_sd_mae=np.abs(e.std(axis=0)-a.std(axis=0)).mean())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=24)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    dest=args.output
    (dest/'cases').mkdir(exist_ok=True,parents=True)
    manifest=json.loads((root/'fixtures'/'manifest.json').read_text())
    for filename,expected in manifest['engine_sha256'].items():
        assert sha((root/filename).read_bytes())==expected
    assert sha((root/'engine'/'iq_policy.json').read_bytes())==manifest['policy_sha256']
    info=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
              threadpoolctl=threadpoolctl.__version__,script_sha256=sha(Path(__file__).read_bytes()),
              manifest_sha256=sha((root/'fixtures'/'manifest.json').read_bytes()))
    if Path('/proc/cpuinfo').exists():
        info['cpu']=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                         if line.startswith('model name')),'unknown')
    env=dest/'environment.json'
    if env.exists() and args.resume:
        assert json.loads(env.read_text())==info,'Code, inputs or environment changed. Use a fresh destination.'
    else:
        if list((dest/'cases').glob('*.json')):
            raise FileExistsError('Select a fresh output directory or --resume.')
        save(env,dump(info))
    for idx,m in enumerate(manifest['cases'][:args.limit]):
        t=time.perf_counter()
        key=m['case']['case_id']
        file=dest/'cases'/(key+'.json')
        if args.resume and file.exists():
            assert json.loads(file.read_text())['case']==m['case']
            continue
        a=run(m,idx)
        save(file,dump(a))
        r=a['arms']['reinforce']
        print(key,round(time.perf_counter()-t,2),r['archive_transcript'],r['archive_empirical'],
              r['archive_point'],r['archive_score_error'],flush=True)

if __name__=='__main__':
    main()
