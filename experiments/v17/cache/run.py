"""Fresh and cached London reporting. Use --verify to replay stored records."""
from pathlib import Path
import os,sys,csv,statistics,platform,json,hashlib,argparse
from collections import defaultdict
HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
sys.path.insert(0,str(EXP/'v16/downstream'))
import measure as m
from measure import np,ns,pr,sha,hashmask
ARMS=['all','range','verify']
def token(matrix,req,arm,eps=(21,20)):
    return (matrix,eps,arm,tuple((r['i'],r['j'],r['answer']) for r in req['history']))
def lookup(cache,key,req):
    lower,upper,mask=cache[key]
    if not lower<=req['lower']<=req['upper']<=upper: raise ValueError('No nesting')
    return mask.copy()
def controls(matrix,r):
    k=token(matrix,r,'verify')
    cache={k:(.5,1.5,np.ones(2,dtype=bool))}
    assert lookup(cache,k,dict(r,lower=1.)).all()
    for key,req in [(k,dict(r,lower=.4)),(k,dict(r,upper=1.6)),(token('changed',r,'verify'),r),
                    (token(matrix,r,'verify',(22,20)),r),(token(matrix,dict(r,history=r['history'][:-1]),'verify'),r)]:
        try:lookup(cache,key,req)
        except (KeyError,ValueError):continue
        raise AssertionError('Cache reused without valid preconditions')
def query(X,matrix,req,arm,cache,cold):
    t=ns();key=token(matrix,req,arm);evidence={}
    if arm=='all':mask=np.ones(len(X),bool)
    elif cold:
        mask,log,_=pr.classify(X,req['lower'])
        evidence['log']=log
        if arm=='verify':
            mask,evidence['cut']=pr.propose(X,mask,req['history'],req['lower'])
        cache[key]=(req['lower'],req['upper'],mask.copy())
    else:mask=lookup(cache,key,req)
    a=ns()
    Y=(X**np.array(req['powers']))*np.sqrt(np.array(req['weights']))
    b=ns();idx=m.cKDTree(Y);c=ns()
    D=m.report(Y,mask,idx)
    out=(mask.copy(),D.copy())
    stop=ns()
    rec=dict(total=stop-t,filter=a-t,transform=b-a,index=c-b,report=stop-c,rows=int(mask.sum()),mask=hashmask(mask),
             distance_hash=sha(D.tobytes()),proof=evidence)
    return rec,out
def generate(out):
    out.mkdir(parents=True,exist_ok=True)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    env=dict(hashes=m.identity(),script=sha(Path(__file__).read_bytes()),numpy=np.__version__,scipy=m.scipy.__version__,
        python=sys.version,platform=platform.platform(),cpu=sorted(os.sched_getaffinity(0)),threads=1,
        model=next(s.split(':')[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')))
    ident=out/'identity.json'
    if ident.exists():assert json.loads(ident.read_text())==env
    else:m.store(ident,env)
    cases,mat,truth=m.inputs()
    for j,seed in enumerate(m.SEEDS):
        o=cases[seed,5000];X=mat[o['matrix']];Y=truth[seed,5000];T=1.05*Y>=max(Y)-1e-12
        fp=out/f'fits_{seed}.json'
        if not fp.exists():m.store(fp,[m.fit(X,o['history'],lo,seed) for lo in (.5,1.)])
        req=json.loads(fp.read_text());controls(o['matrix'],req[0])
        assert req[0]['history']==req[1]['history']==o['history']
        ref=[]
        for r in req:
            F=X**r['powers']*np.sqrt(r['weights'])
            ref.append(m.report(F,np.ones(len(X),bool)))
        # Exercise both paths before measurement.
        tmp={}
        query(X,o['matrix'],req[0],'verify',tmp,True)
        query(X,o['matrix'],req[1],'verify',tmp,False)
        for rep in range(6):
            dest=out/f'{seed}_{rep}.gz'
            if dest.exists():continue
            record={}
            for pos in range(len(ARMS)):
                arm=ARMS[(pos+j+rep)%len(ARMS)]
                cache={};series=[]
                for k,r in enumerate(req):
                    rec,(mask,D)=query(X,o['matrix'],r,arm,cache,k==0)
                    assert mask[T].all() and np.allclose(D,ref[k][mask],atol=1e-12,rtol=1e-12)
                    rec.update(position=pos,max_abs_error=float(np.max(abs(D-ref[k][mask]))))
                    series.append(rec)
                record[arm]=series
            m.store(dest,record);print('Completed',seed,rep,flush=True)
def summarize(out,make):
    meta=json.loads((out/'identity.json').read_text())
    assert meta['hashes']==m.identity() and meta['script']==sha(Path(__file__).read_bytes())
    cases,mat,truth=m.inputs();rows=[];checks={};pair=[]
    for j,seed in enumerate(m.SEEDS):
        o=cases[seed,5000];X=mat[o['matrix']];y=truth[seed,5000];T=1.05*y>=max(y)-1e-12
        a,b=json.loads((out/f'fits_{seed}.json').read_text())
        assert a['history']==b['history']==o['history'] and len(a['history'])==14 and a['lower']==.5 and b['lower']==1. and a['upper']==b['upper']==1.5
        controls(o['matrix'],a)
        for rep in range(6):
            rec=m.b.load(out/f'{seed}_{rep}.gz')
            for arm in ARMS:
                cold,warm=rec[arm];p=cold['proof']
                if arm=='all':mask=np.ones(len(X),bool)
                else:
                    key=(seed,arm,sha(json.dumps(p,sort_keys=True).encode()))
                    if key not in checks:
                        R,_,_=pr.classify(X,.5,p['log'])
                        if arm=='verify':
                            assert len(p['cut']['pivots'])==12
                            R=pr.replay(X,R,a['history'],.5,p['cut'])
                        checks[key]=R
                    mask=checks[key]
                assert mask[T].all() and warm['proof']=={}
                u=hashmask(mask)
                for k,(r,f) in enumerate(zip([cold,warm],[a,b])):
                    assert ARMS[(r['position']+j+rep)%3]==arm
                    assert r['rows']==int(mask.sum()) and r['mask']==u and r['max_abs_error']<=2e-12
                    assert r['total']==sum(r[t] for t in ('filter','index','report','transform')) and r['total']>0
                    if rep==0:
                        F=X**f['powers']*np.sqrt(f['weights'])
                        dist=m.report(F,mask,m.cKDTree(F))
                        exact=m.report(F,mask)
                        assert np.allclose(dist,exact,atol=1e-12,rtol=1e-12)
                    rows.append(dict(seed=seed,truth='linear',arm=arm,stage=['first','narrow'][k],rep=rep,position=r['position'],
                         rows=r['rows'],targets=int(T.sum()),coverage=1,misses=0,precision=float(T.sum()/mask.sum()),recall=1,
                         alpha=max(0.,float(y.max()-1.05*y[mask].min())),fit_ms=f['fit_ms'],**{q+'_ms':r[q]/1e6 for q in ['total','filter','transform','index','report']}))
                pair.append(dict(seed=seed,arm=arm,rep=rep,rows=cold['rows'],first=cold['total']/1e6,narrow=warm['total']/1e6,
                         combined=(cold['total']+warm['total'])/1e6,both_with_fit=(cold['total']+warm['total'])/1e6+a['fit_ms']+b['fit_ms']))
    groups=[]
    for arm in ARMS:
        vals=[r for r in pair if r['arm']==arm]
        groups.append(dict(arm=arm,inputs=3,reps=6,**{k:sum(statistics.median(r[k] for r in vals if r['seed']==s) for s in m.SEEDS)
                           for k in ('rows','first','narrow','combined','both_with_fit')}))
    paired=[]
    for other in ('range','all'):
        sel=lambda ar:[r['alpha'] for r in rows if r['arm']==ar and r['stage']=='narrow' and r['rep']==0]
        x,y=sel('verify'),sel(other);d=np.array(x)-np.array(y)
        paired.append(dict(dataset='London',truth='linear',left='verify',right=other,eligible=3,joint=3,alpha_left=statistics.mean(x),
                       alpha_right=statistics.mean(y),lower=int(sum(d< -1e-12)),tied=int(sum(abs(d)<=1e-12)),higher=int(sum(d>1e-12))))
    for name,table in [('trials',rows),('sequences',pair),('summary',groups),('paired_alpha',paired)]:
        p=out/(name+'.csv')
        if make:
            with p.open('w',newline='') as stream:
                wr=csv.DictWriter(stream,fieldnames=table[0]);wr.writeheader();wr.writerows(table)
        else:assert list(csv.DictReader(p.open()))==[{k:str(v) for k,v in t.items()} for t in table]
    print((out/'summary.csv').read_text())
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify',action='store_true');mode.add_argument('--run',action='store_true');ap.add_argument('--out',type=Path)
    opts=ap.parse_args()
    if opts.run:
        if not opts.out:ap.error('Use an external --out directory.')
        generate(opts.out)
    summarize(opts.out or HERE/'measured',opts.run)
