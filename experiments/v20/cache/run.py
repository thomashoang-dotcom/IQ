"""Return-only workload. Extends the v19 referee's proposed catalog cache."""
from pathlib import Path
import os,sys,itertools,time,json,statistics,collections,csv,io,argparse,gzip,math
if not __debug__:raise RuntimeError('Enable assertions.')
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'v19/delivery'))
import delivery as d
np=d.np
base=d.select
arms=('buyer_screen','catalog','both')
def select(X,matrix,r,arm,cache,first):
    if arm=='buyer_screen':return base(X,matrix,r,'verify+screen',cache,first)
    key=(matrix,r['lower'],r['upper'],(21,20))
    mask=cache['shared'][key].copy()
    if arm=='both':mask &= d.old.base.lookup(cache,d.old.base.token(matrix,r,'verify+screen'),r)
    return mask,{}
def table(out,key,rows,generate):
    dest=out/(key+'.csv')
    b=io.StringIO()
    w=csv.DictWriter(b,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    if generate:dest.write_bytes(b.getvalue().encode())
    else:assert dest.read_bytes()==b.getvalue().encode()
def main(out,generate):
    if generate:
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
        out.mkdir(parents=True,exist_ok=False)
        env=d.environment()
        env['driver']=d.sha(Path(__file__).read_bytes())
        (out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    env=json.loads((out/'environment.json').read_bytes())
    assert len(env['cpu'])==1 and env['threads']==1 and env['sources']==d.sources()
    assert env['driver']==d.sha(Path(__file__).read_bytes())
    runs=[];cases=[];seen=set()
    for city,seed,j,o,X,Y in d.old.cases():
        matrix=o['matrix']
        assert matrix not in seen
        seen.add(matrix)
        src=d.D/'measured'
        cold,r=json.loads((src/f'{city}_{seed}_fits.json').read_bytes())
        warm=d.m.b.load(src/f'{city}_{seed}_0.gz')['verify+screen']
        assert len(o['history'])==14 and r['turns']==cold['turns']==15 and r['lower']==1
        T=1.05*Y>=Y.max()-1e-12
        file=out/f'{city}_{seed}.gz'
        if generate:
            start=time.perf_counter_ns()
            new,log,_=d.pr.classify(X,r['lower'])
            record=dict(build=time.perf_counter_ns()-start,matrix=matrix,log=log,rep=[])
        else:record=json.load(gzip.open(file))
        assert record['matrix']==matrix and record['build']>0
        cat=d.pr.classify(X,r['lower'],record['log'])[0]
        if generate:assert np.array_equal(new,cat)
        legacy=d.pr.classify(X,cold['lower'],warm[0]['proof']['log'])[0]
        prior=d.pr.replay(X,legacy,o['history'],cold['lower'],warm[0]['proof']['cut'])
        cache={d.old.base.token(matrix,cold,'verify+screen'):(cold['lower'],cold['upper'],prior.copy()),
              'shared':{(matrix,r['lower'],r['upper'],(21,20)):cat.copy()}}
        lines=d.reference(X,r,False)[0]
        expected={'buyer_screen':prior&d.old.screen(X,r['lower'])[0],'catalog':cat,'both':cat&prior}
        times=collections.defaultdict(list)
        d.select=select
        try:
            for arm,mask in expected.items():
                m,payload,_,meta=d.render(X,r,matrix,arm,cache,False)
                assert np.array_equal(m,mask) and mask[T].all()
                assert payload==b''.join(lines[i] for i in np.flatnonzero(mask))
                if arm=='buyer_screen':assert meta['payload']==warm[1]['payload']
            for rep,order in enumerate(itertools.permutations(arms)):
                for pos,arm in enumerate(order):
                    if generate:
                        m,payload,_,meta=d.render(X,r,matrix,arm,cache,False)
                        assert np.array_equal(m,expected[arm])
                        record['rep'].append(meta)
                    meta=record['rep'][3*rep+pos]
                    mask=expected[arm]
                    assert meta['mask']==d.hashmask(mask) and meta['payload']==d.sha(b''.join(lines[i] for i in np.flatnonzero(mask)))
                    assert meta['rows']==int(mask.sum()) and meta['total']==sum(meta[k] for k in d.PHASES)>0
                    ms=meta['total']/1e6
                    runs.append(dict(city=city,seed=seed,rep=rep,position=pos,arm=arm,rows=meta['rows'],ms=ms,sha256=meta['payload']))
                    times[arm].append(ms)
        finally:d.select=base
        assert len(record['rep'])==18
        if generate:file.write_bytes(gzip.compress(json.dumps(record,separators=(',',':')).encode(),mtime=0))
        cases.append(dict(city=city,seed=seed,build=record['build']/1e6,targets=int(T.sum()),
               **{a+'_rows':int(mask.sum()) for a,mask in expected.items()},
               **{a:statistics.median(times[a]) for a in arms}))
    summary=[]
    for city in ['London','Dallas','Denver']:
        items=[z for z in cases if z['city']==city]
        assert len(items)==3
        row={k:sum(r[k] for r in items) for k in list(items[0])[2:]}
        saved=row['buyer_screen']-row['both']
        row['payback_batches']=math.ceil(row['build']/saved) if saved>0 else 'never'
        print(city,row,flush=True);summary.append(dict(city=city,**row))
    for name,rows in [('trials',runs),('inputs',cases),('summary',summary)]:table(out,name,rows,generate)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--run',action='store_true');g.add_argument('--verify',action='store_true')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.run and not args.out:p.error('Choose a new output directory')
    main(args.out or D/'measured',args.run)
