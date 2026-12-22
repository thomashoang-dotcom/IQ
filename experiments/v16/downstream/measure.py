"""London reporting from fitted preferences. No oracle crosses the query interface."""
from pathlib import Path
import os,sys,csv,hashlib,platform,json,gzip
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
if not __debug__:raise RuntimeError("Use Python with assertions enabled.")
ROOT=Path(__file__).resolve().parent
EXP=ROOT.parent.parent
B=EXP/'v14/batch'
ENGINE=EXP/'v14/acquisition/engine'
sys.path[:0]=[str(B),str(ENGINE)]
import batch as b
b.DATA=B/'data'
from batch import np,sha,hashmask,ns,scipy
from downstream import report,cKDTree
from utility_compare.joint_learner import JointUtilityLearner
import proofs as pr

SEEDS=(73137,73139,73141)
STAGES=('cold','repeat','new','change')
ARMS=('all','range','verify','adaptive')
PLANS=('scan','index')
REPS=3
SAMPLE=128

def store(path,obj):
    tmp=path.with_suffix('.part')
    data=json.dumps(obj,allow_nan=False,default=lambda x:x.item(),sort_keys=True,indent=None if path.suffix=='.gz' else 2).encode()
    tmp.write_bytes(gzip.compress(data,compresslevel=4,mtime=0) if path.suffix=='.gz' else data)
    tmp.replace(path)

def identity():
    sources=[ROOT/'measure.py',ROOT/'proofs.py',ROOT/'PLAN.md',ENGINE/'utility_compare/joint_learner.py',
             B/'batch.py',B/'verifier.py',B/'downstream.py',B/'data/hashes.json']
    return {f.relative_to(EXP).as_posix():sha(f.read_bytes()) for f in sources}

def inputs():
    obs,mats=b.data()
    chosen={(o['seed'],o['n']):o for o in obs if o['city']=='London' and o['truth']=='linear' and o['n'] in (1000,5000)}
    assert len(chosen)==6
    with np.load(b.DATA/'evaluator_only.npz',allow_pickle=False) as u:
        users={k:u[o['case_id']] for k,o in chosen.items()}
    return chosen,mats,users

def simulator(seed,X,original,prior):
    """Only this simulator and the evaluator have oracle access."""
    g=np.random.default_rng(820000+seed)
    w=g.dirichlet(np.ones(6))
    scores=(X**g.uniform(.5,1.5,6))@w
    def answer(y):
        diff=y['i'],y['j']
        delta=scores[diff[0]]-scores[diff[1]]
        assert abs(delta)>1e-12
        return dict(y,answer=int(np.sign(delta)))
    new=[answer(row) for row in original]
    for h in original:assert h['answer']*(prior[h['i']]-prior[h['j']])>1e-12
    return [original,original,new,original],[prior,prior,scores,prior]

def fit(X,history,lower,seed):
    start=ns()
    model=JointUtilityLearner(X.shape[1],(lower,1.5),seed=seed)
    model.fit()
    for q in history:
        model.observe(X[q['i']],X[q['j']],q['answer'])
    duration=ns()-start
    return dict(history=history,lower=lower,upper=1.5,turns=15,volunteered=0,
        learner_seed=seed,weights=model.weights.tolist(),powers=model.powers.tolist(),
        fit_ms=duration/1e6,converged=model.last_fit['point_optimizer_converged'])

def key(o,req):
    return (o['matrix'],req['lower'],req['upper'],1.05,tuple(tuple(z[k] for k in ['i','j','answer']) for z in req['history']),
            tuple(req['weights']),tuple(req['powers']))

def run_pipeline(X,o,requests,calX,calH,plan,arm):
    """Private caches per pipeline trial. A repeat cost includes copying all answers."""
    ranges={};answers={};calib={};records=[]
    for stage,req in zip(STAGES,requests):
        start=ns()
        h=key(o,req)
        if h in answers:
            mask,D=answers[h]
            output=(mask.copy(),D.copy())
            end=ns()
            assert stage in ('repeat','new')
            records.append((dict(stage=stage,cache='answer',total_ns=end-start),{},output))
            continue
        lo=req['lower']; rk=h[:4]; hist=req['history']
        evidence={};calibration=0;build=0;probe=0;verify=0;predict=0;removal=0.
        if arm=='adaptive':
            if lo not in calib:
                a=ns()
                Rc,clog,stats=pr.classify(calX,lo)
                mid=ns()
                Mc,cobj=pr.propose(calX,Rc,calH,lo)
                finish=ns()
                calib[lo]=(finish-mid,float(1-Mc.sum()/Rc.sum()))
                calibration=finish-a
                evidence['calibration']=dict(log=clog,obj=cobj,kept=int(Mc.sum()),range_rows=int(Rc.sum()))
            predict,removal=calib[lo]
        if arm=='all':
            R=np.ones(len(X),dtype=bool)
            cache='none'
        elif rk in ranges:
            R=ranges[rk]
            cache='range'
        else:
            a=ns()
            R,log,stats=pr.classify(X,lo)
            ranges[rk]=R
            build=ns()-a
            cache='miss'
            evidence['range']=dict(log=log,stats=stats)
        tic=ns()
        Y=(X**np.array(req['powers']))*np.sqrt(np.array(req['weights']))
        mid=ns()
        idx=cKDTree(Y) if plan=='index' else None
        last=ns()
        use=arm=='verify'
        if arm=='adaptive':
            ix=np.random.default_rng(92617).choice(np.flatnonzero(R),SAMPLE,replace=False)
            sample=np.zeros(len(R),dtype=bool);sample[ix]=True
            t0=ns()
            sample_data=report(Y,sample,idx)
            probe=ns()-t0
            use=bool(probe*int(R.sum())*removal/SAMPLE>predict)
        q=ns()
        if use:
            M,obj=pr.propose(X,R,hist,lo)
            evidence['proof']=obj
            verify=ns()-q
        else:M=R.copy()
        begin=ns()
        D=report(Y,M,idx)
        done=ns()
        answers[h]=(M,D)
        output=(M.copy(),D.copy())
        end=ns()
        assert stage!='repeat'
        if use: assert len(obj['pivots'])==12
        if arm=='adaptive':
            evidence['sample_distances']=sha(sample_data.tobytes())
        obs=dict(stage=stage,cache=cache,calibration_ns=calibration,range_ns=build,range_rows=int(R.sum()),
            transform_ns=mid-tic,index_ns=last-mid,verify_used=int(use),decision_ns=q-last,probe_ns=probe,verify_ns=verify,
            predicted_cost_ns=predict,predicted_fraction=removal,report_ns=done-begin,finish_ns=end-done,total_ns=end-start)
        records.append((obs,evidence,output))
    return records

def retain(seed,rep,dest,source,plans=PLANS,arms=ARMS):
    obs,mats,truth=source
    o=obs[seed,5000]
    cal=obs[SEEDS[(SEEDS.index(seed)+1)%len(SEEDS)],1000]
    X=mats[o['matrix']];calX=mats[cal['matrix']]
    history,scores=simulator(seed,X,o['history'],truth[seed,5000])
    path=dest/f'fits_{seed}.json'
    if path.exists(): requests=json.loads(path.read_text())
    else:
        cold=fit(X,history[0],.5,seed)
        requests=[cold,cold,fit(X,history[2],.5,seed),fit(X,history[3],1.,seed)]
        store(path,requests)
    ref=[None]*4
    order=[(p,a) for p in plans for a in arms]
    offset=(SEEDS.index(seed)*3+rep*5)%len(order)
    for pnum,(plan,arm) in enumerate(order[offset:]+order[:offset]):
        name=dest/f'{seed}_{rep}_{plan}_{arm}.gz'
        if name.exists():continue
        rec=run_pipeline(X,o,requests,calX,cal['history'],plan,arm)
        for i,(r,e,(M,D)) in enumerate(rec):
            if ref[i] is None:
                req=requests[i]
                Y=(X**np.array(req['powers']))*np.sqrt(np.array(req['weights']))
                ref[i]=report(Y,np.ones(len(X),dtype=bool),cKDTree(Y))
            assert np.allclose(D,ref[i][M],atol=1e-12,rtol=1e-12)
            assert np.isfinite(D).all() and D.shape==(int(M.sum()),8)
            assert np.all(M[1.05*scores[i]>=scores[i].max()-1e-12])
            r.update(rep=rep+1,position=pnum+1,seed=seed,plan=plan,arm=arm,retained=int(M.sum()),mask=hashmask(M),distances=sha(D.tobytes()))
        store(name,[[r,e] for r,e,_ in rec])
        print(seed,rep,plan,arm,'ms', [round(r['total_ns']/1e6,3) for r,_,_ in rec],flush=True)

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    env=dict(sources=identity(),numpy=np.__version__,scipy=scipy.__version__,python=sys.version,
             hardware=next((s.split(':')[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else 'unknown',
             platform=platform.platform(),cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,threads=1)
    if (dest/'environment.json').exists():
        assert json.loads((dest/'environment.json').read_text())==env,'New source or machine, use another directory.'
    store(dest/'environment.json',env)
    src=inputs()
    o=src[0][73137,1000];X=src[1][o['matrix']]
    for lo in (.5,1.):
        R,log,stats=pr.classify(X,lo)
        M,obj=pr.propose(X,R,o['history'],lo)
        assert np.array_equal(M,pr.replay(X,R,o['history'],lo,obj))
        assert np.allclose(report(X,M),report(X,M,cKDTree(X)))
    for rep in range(REPS):
        for seed in SEEDS[rep:]+SEEDS[:rep]:
            retain(seed,rep,dest,src)
