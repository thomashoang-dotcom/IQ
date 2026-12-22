"""Sensitivity: bound every comparison multiplier, including inconsistent histories.

Uses precisely the v16 robust test with revised LP proposals. Restrict comparisons
to [0,64] each. All bound and mask checks remain unchanged. New cohort only.
"""
from run import *
import tempfile,functools
orig=v.lp
def limited(*args,**kw):
    mask=kw['A_eq'][0]
    b=kw['bounds']
    kw['bounds']=[((0,64) if i<len(b)-1 and not mask[i] else bound) for i,bound in enumerate(b)]
    return orig(*args,**kw)
def create(a):
    v.lp=limited
    job(a)
def main(path,execute,workers):
    out=path/'cap'
    if execute:out.mkdir(exist_ok=True)
    R=ranges.classify(X,load(path/'range.json'))[0]
    obs=[o for o in collect(path) if 'w' in o[0]]
    unique={key(h):h for r,label,k,h,g in obs}
    jobs=[(j,h,R,out/(k+'.gz')) for j,(k,h) in enumerate(unique.items())]
    if execute:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for j,_ in enumerate(pool.map(create,jobs)):
                if j%10==0:print(j,'of',len(jobs),flush=True)
    positive=v.positive
    @functools.lru_cache(50000)
    def memo(t,a):return positive(dict(t),a)
    v.positive=lambda t,a:memo(tuple(t.items()),a)
    records={}
    for j,h,_,f in jobs:
        r=records[key(h)]=json.loads(gzip.decompress(f.read_bytes()))
        audit(h,R,r)
    rows=[]
    for r,label,k,h,g in obs:
        y=np.array(r['scores']);target=set(np.flatnonzero(1.05*y>=max(y)-1e-12).tolist())
        for arm,obj in records[key(h)].items():
            ids=set(obj['ids'])
            if arm!='observed' or label=='clean':assert target<=ids
            rows.append(dict(seed=r['seed'],truth=r['truth'],session=r['id'],condition=label,arm=arm,digest=key(h),retained=len(ids),
                             targets=len(target),misses=len(target-ids),precision=len(target&ids)/max(1,len(ids)),recall=len(target&ids)/len(target),
                             lp=obj['n'],seconds=obj['seconds']))
    cost=[]
    for arm in ('observed','plain','reuse'):
        z=[i[arm] for i in records.values()]
        cost.append(dict(arm=arm,histories=len(z),total_lp=sum(e['n'] for e in z),median_s=statistics.median(e['seconds'] for e in z),
                         total_s=sum(e['seconds'] for e in z),mean_rows=statistics.mean(len(e['ids']) for e in z)))
    print(cost,flush=True)
    for name,values in [('cost',cost),('cases',rows)]:
        p=out/(name+'.csv')
        if execute:writecsv(p,values)
        else:
            assert list(csv.DictReader(p.open()))==[{k:str(x) for k,x in r.items()} for r in values]
if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2]=='run',int(sys.argv[3]))
