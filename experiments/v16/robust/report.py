from run import *
import tempfile,functools
from collections import defaultdict
from statistics import mean,median
def emit(out,dest):
    ident=load(out/'identity.json')
    for rel,digest in ident['sources'].items():assert sha(EXP/rel)==digest
    obs=collect(out)
    R,_,_=ranges.classify(X,load(out/'range.json'))
    assert R.sum()==63
    # The continuous checks are pure functions. Repeated multipliers/corners are frequent.
    orig=v.positive
    @functools.lru_cache(50000)
    def cached(terms,a):return orig(dict(terms),a)
    v.positive=lambda t,a:cached(tuple(t.items()),a)
    # Independent audit against every corrected history.
    records={}
    for r,label,k,h,g in obs:
        uid=key(h)
        if uid not in records:
            q=records[uid]=json.loads(gzip.decompress((out/'proofs'/(uid+'.gz')).read_bytes()))
            audit(h,R,q)
    print('All',len(records),'distinct histories passed branch replay.',flush=True)
    scored=[];timed=[];group=defaultdict(list);seen=set()
    for r,label,k,h,g in obs:
        uid=key(h);q=records[uid]
        y=np.array(r['scores'])
        T=set(np.flatnonzero(1.05*y>=y.max()-1e-12).tolist())
        assert T and T<=set(maskids(R))
        split='new' if 'w' in r else 'archive'
        for arm,result in q.items():
            S=set(result['ids'])
            if arm!='observed' or label=='clean':assert T<=S
            a=dict(cohort=split,session=r['id'],seed=r['seed'],truth=r['truth'],condition=label,case_digest=uid,
                   correction=0 if k is None else k+1,margin=g,turns=15,arm=arm,rows=len(S),target=len(T),
                   missed=len(T-S),full=int(T<=S),favorite_kept=int(int(np.argmax(y)) in S),
                   precision=len(T&S)/max(1,len(S)),recall=len(T&S)/len(T),
                   alpha=max([0.]+[float(y.max()-1.05*y[u]) for u in S-T]) if T<=S else '',
                   calls=result['n'],seconds=result['seconds'])
            scored.append(a)
            if (uid,arm) not in seen:
                timed.append(dict(digest=uid,arm=arm,seconds=result['seconds'],calls=result['n'],rows=len(S)))
                seen.add((uid,arm))
            group[(split,label,arm)].append(a)
    writecsv(dest/'cases.csv',scored)
    writecsv(dest/'timings.csv',timed)
    summary=[]
    for (split,label,arm),rows in group.items():
        summary.append(dict(cohort=split,condition=label,arm=arm,sessions=len(rows),distinct=len(set(r['case_digest'] for r in rows)),
          full=sum(r['full'] for r in rows),missed=sum(r['missed'] for r in rows),
          favorites=sum(r['favorite_kept'] for r in rows),mean_size=mean(r['rows'] for r in rows),
          mean_precision=mean(r['precision'] for r in rows),mean_recall=mean(r['recall'] for r in rows)))
    writecsv(dest/'summary.csv',summary)
    alpha=[]
    for split in ('new','archive'):
        for f in ['linear','nonlinear']:
            for label in load(HERE/'plan.json')['conditions']:
                for b in ('plain','observed'):
                    dd={arm:{r['session']:r for r in group[(split,label,arm)] if r['truth']==f} for arm in ('reuse',b)}
                    l=dd['reuse'];rr=dd[b]
                    assert l.keys()==rr.keys()
                    valid=[i for i in l if l[i]['full'] and rr[i]['full']]
                    diffs=[l[i]['alpha']-rr[i]['alpha'] for i in valid]
                    alpha.append(dict(catalog='NYC2023',cohort=split,truth=f,condition=label,left='reuse',right=b,
                              eligible=len(l),joint=len(valid),lower=sum(z < -1e-12 for z in diffs),
                              tied=sum(abs(z)<=1e-12 for z in diffs),higher=sum(z>1e-12 for z in diffs),
                              left_mean=mean(l[i]['alpha'] for i in valid) if valid else '',
                              right_mean=mean(rr[i]['alpha'] for i in valid) if valid else ''))
    writecsv(dest/'paired_alpha.csv',alpha)
    time_rows=[]
    for a in ('observed','plain','reuse'):
        t=[z for z in timed if z['arm']==a]
        time_rows.append(dict(arm=a,unique=len(t),lp_count=sum(z['calls'] for z in t),median_calls=median(z['calls'] for z in t),median_s=median(z['seconds'] for z in t),total_s=sum(z['seconds'] for z in t),mean_outer=mean(z['rows'] for z in t)))
    writecsv(dest/'cost.csv',time_rows)
    print((dest/'cost.csv').read_text(),flush=True)
if __name__=='__main__':
    out=Path(sys.argv[1])
    if sys.argv[2]=='write':emit(out,out)
    else:
        with tempfile.TemporaryDirectory() as d:
            emit(out,Path(d))
            for f in Path(d).glob('*.csv'):
                assert list(csv.DictReader(f.open()))==list(csv.DictReader((out/f.name).open())),f.name
