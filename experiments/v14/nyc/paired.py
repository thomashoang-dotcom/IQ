"""Matched post-interview cost of exact NYC membership with vs without ceiling reuse."""
from search import Catalog,run,simplex,clock,np,csv_save,write,scipy
from finish import inputs,Checker,cover,process
import argparse,multiprocessing as mp,sys,os,hashlib,gzip,json,platform,statistics,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
BASE=Path(__file__).resolve().parent
def read(fn):return json.loads(gzip.decompress(fn.read_bytes()))
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def job(arg):
    cpu,tags,save,repeats=arg
    os.sched_setaffinity(0,{cpu})
    xx,h=inputs()
    X=np.asarray(xx)
    simplex(np.eye(4))
    c=Catalog(xx)
    c.fit_range()
    check=Checker(xx,cover(X))
    rows=[]
    for tag,num in tags:
        past={}
        for rep in range(repeats):
            for transfer in ([True,False] if (num+rep)%2==0 else [False,True]):
                method='box' if transfer else 'row'
                check.interval.cache_clear()
                t=clock()
                stats,ob,kept,seen=run(c,h[tag],tag,rep+1,transfer)
                base=clock()-t
                t=clock()
                keep=set(kept)
                lat=set(seen)
                extra=clock()-t
                it,mix,sets,rec,_=process(X,check,h[tag],tag,rep+1,keep,lat)
                elapsed=base+rec['elapsed']+extra
                assert sets['witnessed']==sets['kept']
                obj=dict(objects=ob,kept=kept,witnessed=seen,finish=it,end=sets['kept'])
                ident=digest(obj)
                assert past.setdefault(method,ident)==ident
                if not rep:write(save/(tag+'_'+method+'.json.gz'),obj)
                last=stats[-1]
                record=dict(history=tag,rep=rep+1,method=method,cpu=cpu,tests=last['tested'],
                   LP=last['lp_sec'],admit=last['check_sec'],witness=last['witness_sec'],
                   base=base,completion=rec['elapsed'],seconds=elapsed,size=len(sets['kept']),proof=ident)
                print(tag,rep+1,method,record['tests'],round(elapsed,3),record['size'],flush=True)
                rows.append(record)
        csv_save(save/(tag+'.csv'),[r for r in rows if r['history']==tag])
    return rows
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--reps',type=int,default=3)
    args=ap.parse_args()
    dest=args.output
    dest.mkdir(parents=True,exist_ok=False)
    hh=inputs()[1]
    tags=[x for x in sorted(hh) if x.startswith('73')]
    # Balance histories with and without a nontrivial last phase.
    order=[0,1,2,4,5,3]
    pairs=[(tags[i],i) for i in order]
    cpus=sorted(os.sched_getaffinity(0))[-min(args.workers,6):]
    tasks=[(cpu,pairs[i::len(cpus)],dest,args.reps) for i,cpu in enumerate(cpus)]
    (dest/'environment.json').write_text(json.dumps(dict(cpus=cpus,python=sys.version,platform=platform.platform(),
     numpy=np.__version__,scipy=scipy.__version__,reps=args.reps,files={x:hashlib.sha256((BASE/x).read_bytes()).hexdigest()
     for x in ('paired.py','search.py','finish.py','finish_check.py')}),indent=2))
    with ProcessPoolExecutor(max_workers=len(cpus),mp_context=mp.get_context('spawn')) as pool:
        groups=list(pool.map(job,tasks))
    rows=[r for g in groups for r in g]
    csv_save(dest/'trials.csv',rows)
    report=[]
    for tag in tags:
        item=dict(history=tag)
        for m in ('row','box'):
            a=[r for r in rows if r['history']==tag and r['method']==m]
            assert len(a)==args.reps
            for col in ('seconds','tests','size'):
                item[m+'_'+col]=statistics.median([r[col] for r in a])
        assert item['row_size']==item['box_size']
        item['ratio']=item['row_seconds']/item['box_seconds']
        report.append(item)
    csv_save(dest/'summary.csv',report)
if __name__=='__main__':main()
