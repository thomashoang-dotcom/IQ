"""Compare ordinary dominance and coordinate extension on five distinct NYC histories."""
from pathlib import Path
import argparse, sys, os, json, hashlib, platform, multiprocessing as mp, statistics
from concurrent.futures import ProcessPoolExecutor
from types import MethodType

BASE=Path(__file__).resolve().parent
NYC=BASE.parent/'v14'/'nyc'
sys.path.insert(0,str(NYC))
from search import Catalog, run, simplex, clock, np, csv_save, write, scipy
from finish import inputs, Checker, cover, process
from check import load
if not __debug__: raise RuntimeError('Enable assertions.')
def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(o):
    return hashlib.sha256(json.dumps(o,separators=(',',':')).encode()).hexdigest()
def no_extension(self,x,rivals,pi,lam,wins,losses,extend):
    assert extend
    return Catalog.proof_box(self,x,rivals,pi,lam,wins,losses,False)
def arms(i,rep):
    a=['dominance','ceiling']
    return a if (i+rep)%2==0 else a[::-1]
def histories():
    h=inputs()[1]
    assert h['73141-linear']==h['73141-nonlinear']
    tags=sorted(t for t in h if t.startswith('73') and t!='73141-nonlinear')
    assert len({digest(h[tag]) for tag in tags})==len(tags)==5
    return tags
def job(arg):
    cpu,tags,dest,reps=arg
    os.sched_setaffinity(0,{cpu})
    xx,h=inputs()
    simplex(np.eye(4))
    start=clock()
    c=Catalog(xx)
    c.order=c.order[::-1]
    assert np.all(np.diff(c.X.mean(1)[c.order])<=0)
    t=clock()
    range_info=c.fit_range()
    after=clock()
    prior=np.flatnonzero(c.pre).tolist()
    assert prior==load(NYC/'results/range.json.gz')['pre']
    tsky=clock()
    checker=Checker(xx,cover(c.X))
    meta=dict(cpu=cpu,build_s=t-start,range_s=after-t,cover_s=clock()-tsky,range_rows=len(prior),range_info=range_info)
    (dest/f'preparation-{cpu}.json').write_text(json.dumps(meta,indent=2))
    rows=[]
    standard=c.proof_box
    for tag,i in tags:
        sigs={}
        for rep in range(reps):
            for pos,method in enumerate(arms(i,rep)):
                c.proof_box=standard if method=='ceiling' else MethodType(no_extension,c)
                checker.interval.cache_clear()
                start=clock()
                stats,obs,kept,seen=run(c,h[tag],tag,rep+1,True)
                prefinish=clock()-start
                a=clock()
                retained,witnessed=set(kept),set(seen)
                convert=clock()-a
                follow,_,sets,rec,_=process(c.X,checker,h[tag],tag,rep+1,retained,witnessed)
                # Identical clock boundaries to v14/nyc/paired.py.
                elapsed=prefinish+convert+rec['elapsed']
                obj=dict(objects=obs,kept=kept,witnessed=seen,finish=follow,end=sets['kept'],end_witnessed=sets['witnessed'])
                sig=digest(obj)
                assert sigs.setdefault(method,sig)==sig
                if rep==0:write(dest/f'{tag}_{method}.json.gz',obj)
                last=stats[-1]
                entry=dict(history=tag,rep=rep+1,position=pos+1,arm=method,cpu=cpu,
                           tests=last['tested'],successful=last['proofs'],profiles=last['profiles'],
                           lp_s=last['lp_sec'],check_s=last['check_sec'],witness_s=last['witness_sec'],
                           base_s=prefinish,convert_s=convert,completion_s=rec['elapsed'],seconds=elapsed,
                           initial_open=rec['initial'],new_w=rec['added'],new_e=rec['excluded'],
                           unresolved=rec['unresolved'],size=rec['kept'],boxes=rec['boxes'],proof=sig)
                rows.append(entry)
                print(tag,rep+1,method,entry['tests'],round(elapsed,3),entry['size'],entry['unresolved'],flush=True)
                csv_save(dest/f'partial-{cpu}.csv',rows)
    return rows
def summarize(rows,tags,reps):
    out=[]
    for tag in tags:
        r=dict(history=tag)
        for m in ['dominance','ceiling']:
            obs=[o for o in rows if o['history']==tag and o['arm']==m]
            assert len(obs)==reps
            for k in ['tests','successful','size','unresolved','initial_open','new_e','new_w','boxes']:
                vals={int(o[k]) for o in obs}
                assert len(vals)==1
                r[m+'_'+k]=vals.pop()
            for k in ['base_s','completion_s','seconds']:
                r[m+'_'+k]=statistics.median(float(o[k]) for o in obs)
        r['ratio']=r['dominance_seconds']/r['ceiling_seconds']
        r['test_ratio']=r['dominance_tests']/r['ceiling_tests']
        out.append(r)
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--cpus',nargs='+',type=int)
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert 1<=a.workers<=5 and a.reps>0
    allowed=sorted(os.sched_getaffinity(0))
    cpus=a.cpus or allowed[:a.workers]
    assert set(cpus)<=set(allowed) and len(cpus)==len(set(cpus)) and len(cpus)<=a.workers
    tags=histories()
    if a.smoke: tags=tags[:1]; cpus=cpus[:1]; a.reps=1
    dest=a.output.resolve()
    dest.mkdir(exist_ok=False,parents=True)
    # Place the shared 73141 transcript first and allow its worker fewer histories.
    order=[4,0,2,1,3] if not a.smoke else [0]
    task=[(tags[i],i) for i in order]
    if len(cpus)==2:groups=[[task[k] for k in (0,2)],[task[k] for k in (1,3,4)]]
    else:groups=[task[i::len(cpus)] for i in range(len(cpus))]
    files={p:fingerprint(NYC/p) for p in ('search.py','check.py','proof/verify.py','proof/catalog.json','finish.py','finish_check.py','histories.json','results/range.json.gz','finish/proofs.json.gz')}
    env=dict(cpus=cpus,program=fingerprint(Path(__file__)),files=files,python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,reps=a.reps,smoke=a.smoke,tags=tags,groups=groups,
             order='reverse stable increasing mean of 4 benefits, both passes',budget='1 range and 14 fixed comparisons, no volunteered judgments',truth='evaluation only, after execution',clock='v14 paired elapsed, excludes reusable preparation and diagnostic relaxation')
    (dest/'environment.json').write_text(json.dumps(env,indent=2))
    with ProcessPoolExecutor(max_workers=len(cpus),mp_context=mp.get_context('spawn')) as pool:
        trialsets=list(pool.map(job,[(cpu,t,dest,a.reps) for cpu,t in zip(cpus,groups)]))
    rows=[entry for group in trialsets for entry in group]
    csv_save(dest/'trials.csv',rows)
    csv_save(dest/'summary.csv',summarize(rows,tags,a.reps))
    for cpu in cpus:(dest/f'partial-{cpu}.csv').unlink()
if __name__=='__main__':main()
