"""Changed report requests with two independent kinds of valid exclusion."""
from pathlib import Path
import os,sys,csv,statistics,json,hashlib,argparse,platform,io,math
D=Path(__file__).resolve().parent
E=D.parents[1]
sys.path.insert(0,str(E/'v16/downstream'))
import measure as m
from measure import np,ns,pr,sha,hashmask
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('cache17',E/'v17/cache/run.py')
base=module_from_spec(spec)
spec.loader.exec_module(base)
ARMS=['all','screen','range','range+screen','verify','verify+screen']
CITIES={'London':5000,'Dallas':1000,'Denver':1000}
REPS=6

def screen(X,lo,saved=None):
    # Adapt the supplied review's 256-bin proposal. The deletion itself uses integers.
    assert lo in (.5,1.) and len(X)>=16
    num,den=(441,400) if lo==.5 else (21,20)
    low=np.floor(2**20*X.T).astype(np.int32,order='C')
    assert low.min()>=0 and low.max()<=2**20
    rival=low*den
    upper=(low+1)*num
    if saved is None:
        score=np.ones(len(X))
        for j in range(X.shape[1]):
            counts=np.r_[0,np.bincount(low[j]>>12,minlength=257).cumsum()]
            score*=counts[(rival[j]//num)>>12]
        ids=np.argpartition(-score,16)[:16].tolist()
    else:ids=saved
    assert len(set(ids))==len(ids)==16 and all(type(i)==int and 0<=i<len(X) for i in ids)
    mask=np.ones(len(X),bool)
    for i in ids:mask &= ~np.all(upper<rival[:,i,None],axis=0)
    return mask,ids

def cases():
    obs,mat=m.b.data()
    with np.load(m.b.DATA/'evaluator_only.npz',allow_pickle=False) as truth:
        for city,n in CITIES.items():
            for j,seed in enumerate(m.SEEDS):
                o,=[r for r in obs if r['city']==city and r['truth']=='linear' and r['n']==n and r['seed']==seed]
                X=mat[o['matrix']];Y=truth[o['case_id']]
                assert X.shape==(n,6) and len(o['history'])==14 and X.min()>=0 and X.max()<=1
                assert all(u['answer']*(Y[u['i']]-Y[u['j']])>0 for u in o['history'])
                yield city,seed,j,o,X,Y

def execute(X,r,arm,matrix,cache,cold):
    t=ns()
    evidence={}
    key=base.token(matrix,r,arm)
    if arm in ('screen','all'):mask=np.ones(len(X),bool)
    elif cold:
        mask,log,_=pr.classify(X,r['lower'])
        evidence['log']=log
        if arm.startswith('verify'):mask,evidence['cut']=pr.propose(X,mask,r['history'],r['lower'])
        cache[key]=(r['lower'],r['upper'],mask.copy())
    else:mask=base.lookup(cache,key,r)
    if arm=='screen' or ('+' in arm and not cold):
        rival,evidence['ids']=screen(X,r['lower'])
        mask &= rival
    a=ns()
    F=X**r['powers']*np.sqrt(r['weights'])
    b=ns();tree=m.cKDTree(F);z=ns()
    dist=m.report(F,mask,tree)
    pair=(mask.copy(),dist.copy())
    stop=ns()
    return pair,dict(proof=evidence,filter=a-t,transform=b-a,index=z-b,report=stop-z,
            total=stop-t,rows=int(mask.sum()),mask=hashmask(mask),dist=sha(dist.tobytes()))

def identity():
    return dict(**m.identity(),driver=sha(Path(__file__).read_bytes()),cache=sha((E/'v17/cache/run.py').read_bytes()))

def generate(out):
    out.mkdir(exist_ok=True,parents=True)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    env=dict(sources=identity(),numpy=np.__version__,scipy=m.scipy.__version__,python=sys.version,
          cpu=sorted(os.sched_getaffinity(0)),platform=platform.platform(),threads=1,
          model=next(l.split(':')[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')))
    if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_bytes())==env
    else:m.store(out/'identity.json',env)
    for city,seed,j,o,X,Y in cases():
        target=1.05*Y>=Y.max()-1e-12
        p=out/f'{city}_{seed}_fits.json'
        if not p.exists():m.store(p,[m.fit(X,o['history'],lo,seed) for lo in (.5,1.)])
        req=json.loads(p.read_bytes())
        mask=np.ones(len(X),bool)
        scans=[m.report(X**r['powers']*np.sqrt(r['weights']),mask) for r in req]
        base.controls(o['matrix'],req[0])
        tmp={}
        for k,r in enumerate(req):execute(X,r,'verify+screen',o['matrix'],tmp,k==0)
        for rep in range(REPS):
            path=out/f'{city}_{seed}_{rep}.gz'
            if path.exists(): continue
            batch={}
            for pos in range(len(ARMS)):
                arm=ARMS[(j+rep+pos)%len(ARMS)]
                cache={};batch[arm]=[]
                for k,r in enumerate(req):
                    (kept,dist),row=execute(X,r,arm,o['matrix'],cache,k==0)
                    assert kept[target].all() and np.allclose(scans[k][kept],dist,rtol=1e-12,atol=1e-12)
                    row.update(position=pos,max_error=float(np.max(abs(scans[k][kept]-dist))))
                    batch[arm].append(row)
            m.store(path,batch)
            print(city,seed,rep,flush=True)

def analyze(out,save):
    assert json.loads((out/'identity.json').read_bytes())['sources']==identity()
    trials=[];pairs=[];summary=[];alpha=[];cost=[];checked={};screened={}
    for city,seed,j,o,X,Y in cases():
        T=1.05*Y>=Y.max()-1e-12
        req=json.loads((out/f'{city}_{seed}_fits.json').read_bytes())
        assert [r['lower'] for r in req]==[.5,1.] and all(r['upper']==1.5 and r['history']==o['history'] and r['turns']==15 for r in req)
        base.controls(o['matrix'],req[0])
        for rep in range(REPS):
            batch=m.b.load(out/f'{city}_{seed}_{rep}.gz')
            for arm in ARMS:
                first,second=batch[arm]
                p=first['proof']
                if arm in ('all','screen'):R=np.ones(len(X),bool)
                else:
                    key=(city,seed,sha(json.dumps(p,sort_keys=True).encode()))
                    if key not in checked:
                        mask,_,_=pr.classify(X,.5,p['log'])
                        if arm.startswith('verify'):mask=pr.replay(X,mask,o['history'],.5,p['cut'])
                        checked[key]=mask
                    R=checked[key]
                for k,(r,rec) in enumerate(zip(req,[first,second])):
                    assert ARMS[(j+rep+rec['position'])%len(ARMS)]==arm
                    mask=R.copy()
                    if arm=='screen' or ('+' in arm and k):
                        ids=rec['proof']['ids']
                        S,_=screen(X,r['lower'],ids)
                        key=(city,seed,k,tuple(ids))
                        if key not in screened:
                            # Independent check using 64-bit integers and the documented row orientation.
                            lower=(X*(1<<20)).astype(np.int64)
                            a,b=(441,400) if not k else (21,20)
                            independent=np.ones(len(X),bool)
                            for q in ids:independent[np.all(a*(lower+1)<b*lower[q],axis=1)]=False
                            assert np.array_equal(S,independent)
                            screened[key]=True
                        mask &= S
                    assert rec['mask']==hashmask(mask) and rec['rows']==mask.sum() and mask[T].all()
                    assert rec['total']==sum(rec[t] for t in ('filter','transform','index','report')) and rec['total']>0
                    assert rec['max_error']<=2e-12
                    if rep==0:
                        F=X**r['powers']*np.sqrt(r['weights'])
                        assert np.allclose(m.report(F,mask,m.cKDTree(F)),m.report(F,mask),atol=1e-12,rtol=1e-12)
                    trials.append(dict(city=city,seed=seed,truth='linear',arm=arm,rep=rep,stage=('first','narrow')[k],position=rec['position'],
                        targets=int(T.sum()),rows=int(mask.sum()),fraction=float(mask.mean()),coverage=1,misses=0,recall=1,precision=float(T.sum()/mask.sum()),
                        alpha=max(0.,float(Y.max()-1.05*Y[mask].min())),fit_ms=r['fit_ms'],**{t+'_ms':rec[t]/1e6 for t in ('filter','transform','index','report','total')}))
                pairs.append(dict(city=city,seed=seed,arm=arm,rep=rep,first=first['total']/1e6,narrow=second['total']/1e6,
                  rows=second['rows'],combined=(first['total']+second['total'])/1e6,both_with_fit=(first['total']+second['total'])/1e6+sum(q['fit_ms'] for q in req)))
    for city in CITIES:
        byarm={}
        for arm in ARMS:
            v=[r for r in pairs if r['arm']==arm and r['city']==city]
            assert len(v)==REPS*3
            g=dict(city=city,arm=arm,inputs=3,reps=REPS,**{k:sum(statistics.median(r[k] for r in v if r['seed']==s) for s in m.SEEDS)
                   for k in ('rows','first','narrow','combined','both_with_fit')})
            summary.append(g);byarm[arm]=g
        for other in ARMS[:-1]:
            A=byarm['verify+screen'];B=byarm[other]
            saving=B['narrow']-A['narrow'];premium=A['first']-B['first']
            cost.append(dict(city=city,left=A['arm'],right=other,first_premium_ms=premium,later_saving_ms=saving,
                    hypothetical_returns=max(0,math.ceil(premium/saving)) if saving>0 else ''))
            def al(ar):return {r['seed']:r['alpha'] for r in trials if r['arm']==ar and r['stage']=='narrow' and r['city']==city and r['rep']==0}
            l,r=al(A['arm']),al(other); assert set(l)==set(r)==set(m.SEEDS)
            d=np.array([l[q]-r[q] for q in m.SEEDS])
            alpha.append(dict(city=city,truth='linear',left=A['arm'],right=other,eligible=3,joint=3,alpha_left=statistics.mean(l.values()),alpha_right=statistics.mean(r.values()),lower=int(sum(d< -1e-12)),tie=int(sum(abs(d)<=1e-12)),higher=int(sum(d>1e-12))))
    for name,rows in [('summary',summary),('paired_alpha',alpha),('trials',trials),('sequences',pairs),('payback',cost)]:
        p=out/(name+'.csv');buf=io.StringIO()
        w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        if save:p.write_bytes(buf.getvalue().encode())
        else:assert p.read_bytes()==buf.getvalue().encode(),name
    print((out/'summary.csv').read_text())
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--run',action='store_true');g.add_argument('--verify',action='store_true')
    ap.add_argument('--out',type=Path);args=ap.parse_args()
    if args.run:
        if not args.out:ap.error('Choose a separate results directory.')
        generate(args.out)
    analyze(args.out or D/'measured',args.run)
