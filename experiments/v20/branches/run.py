"""A controlled change in the set of possible error positions."""
from pathlib import Path
import os,sys,argparse,json,csv,io,hashlib
from collections import Counter
D=Path(__file__).resolve().parent
E=D.parents[1]
sys.path.insert(0,str(E/'v19/transfer'))
import study as t
m=t.m
e=m.e
np=t.np
if not __debug__:raise RuntimeError('Enable assertions')
def report(path,rows,write):
    f=io.StringIO()
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
    w.writeheader(); w.writerows(rows)
    if write:path.write_bytes(f.getvalue().encode())
    else:assert f.getvalue().encode()==path.read_bytes()
def execute(out,generate):
    if generate:
        out.mkdir(parents=True,exist_ok=False)
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    records=[];counts=[];pairs=[]
    for city in ['dallas','denver']:
        for key,(data,group) in t.make(city).items():
            x,h=t.validate(data)
            c=m.g.Catalog(x)
            c.pre=np.ones(len(x),bool)
            c.order=np.argsort(c.X.mean(1),kind='stable')
            cx=m.finish_check.Checker(x,c.sky.tolist())
            m.v.check.ROWS=range(len(x))
            prior=set(range(len(x)))
            ref=m.v.check.load(E/'v19/transfer/measured'/f'{city}-{key[:10]}-0-omit_share.gz')
            assert t.digest(data)==ref['input_sha']
            for i,p in enumerate(ref['opposite']):
                if p is not None:t.audit.audit17.check_conflict(x,e.flip(h,i),p)
            live=[i for i,p in enumerate(ref['opposite']) if p is None]
            assert len(live)>=4 and live==ref['indices']
            prev=set()
            for label in ['1','2','4','all']:
                chosen=live[:int(label)] if label!='all' else live
                bs=[m.ORIGINAL(h,'omit')[i] for i in chosen]
                pp=[]
                for arm in ['omit','omit_share']:
                    path=out/f'{city}-{key[:10]}-{label}-{arm}.gz'
                    if label=='all':
                        path=E/'v19/transfer/measured'/f'{city}-{key[:10]}-0-{arm}.gz'
                    elif generate:
                        e.branches=lambda h,arm:bs
                        try:r=e.measure(c,cx,h,arm)
                        finally:e.branches=m.ORIGINAL
                        r.update(input_sha=t.digest(data),indices=chosen,environment=m.environment())
                        m.v.s.write(path,r)
                    r=m.v.check.load(path)
                    assert r['indices']==chosen and r['arm']==arm and r['input_sha']==t.digest(data)
                    assert not any(r['conflict'])
                    deaths,birth=t.audit.replay(x,prior,m.v.bounds(x),cx,bs,r)
                    n=len(r['ops'])
                    ids=np.flatnonzero(deaths>n).tolist()
                    assert ids==r['outer']==r['seen']==np.flatnonzero(birth<=n).tolist()
                    targets=[set(np.flatnonzero(y.max()-1.05*y<=1e-12)) for _,_,y in group]
                    assert all(z<=set(ids) for z in targets)
                    assert prev<=set(ids)<=set(ref['outer'])
                    if arm=='omit':identical=ids
                    else:assert identical==ids
                    frequencies=Counter(sum(v>0 for v in o[-1]) for o in r['ops'] if o[3]=='cut')
                    row=dict(city=city,history=key[:10],limit=label,viable=len(bs),arm=arm,rows=len(ids),
                             row_lp=r['tests'],cuts=sum(frequencies.values()),transferred=r['transferred'],
                             support_sum=sum(k*v for k,v in frequencies.items()))
                    records.append(row);pp.append(row)
                    for k,v in sorted(frequencies.items()):counts.append({**row,'support':k,'count':v})
                prev=set(ids)
                pairs.append(dict(city=city,history=key[:10],limit=label,branches=len(bs),rows=len(ids),separate=pp[0]['row_lp'],shared=pp[1]['row_lp']))
    summary=[]
    for label in ['1','2','4','all']:
        selected=[r for r in records if r['limit']==label]
        a,b=[[r for r in selected if r['arm']==arm] for arm in ('omit','omit_share')]
        totals=lambda rows,k:sum(r[k] for r in rows)
        summary.append(dict(limit=label,histories=len(a),viable=totals(a,'viable'),rows=totals(a,'rows'),
            separate=totals(a,'row_lp'),shared=totals(b,'row_lp'),cuts=totals(b,'cuts'),support_sum=totals(b,'support_sum'),
            support_max=max(r['support'] for r in counts if r['arm']=='omit_share' and r['limit']==label),
            all_shared_improve=all(x['row_lp']>y['row_lp'] for x,y in zip(a,b))))
        print(summary[-1],flush=True)
    for name,rows in [('summary',summary),('pairs',pairs),('work',records),('frequency',counts)]:
        report(out/(name+'.csv'),rows,generate)
    assert summary[0]['separate']==summary[0]['shared']
if __name__=='__main__':
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    for action in ['--run','--verify']:mode.add_argument(action,action='store_true')
    p.add_argument('--out',type=Path)
    opt=p.parse_args()
    if opt.run and not opt.out:p.error('New measurements need a fresh path')
    execute(opt.out or D/'measured',opt.run)
