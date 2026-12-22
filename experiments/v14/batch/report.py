"""Replay every stored proof and sign, then derive paired tables. No LP calls."""
from batch import *
from witnesses import lower
import collections

def med(rows,k):return statistics.median(r[k] for r in rows)
def mean(rows,k):return statistics.mean(r[k] for r in rows)
def score(mask,U):
    gap=U.max()-1.05*U
    targets=gap<=1e-12
    n=len(U); m=int((mask&targets).sum());size=int(mask.sum()); total=int(targets.sum())
    assert total>0
    return dict(targets=total,retained=size,precision=m/max(1,size),recall=m/total,misses=total-m,
                full=int(total==m),fraction=size/n,alpha=float(np.max(gap[mask&~targets],initial=0)) if m==total else '',
                mask=hashmask(mask))


def audit_arm(X,mask,cases,log,known,U,info):
    arm=log['arm']; ticks=log['ticks']
    x=log['pivots']
    assert len(x)==len(ticks) and len(x)<=N and all(a[0]<=b[0] and a[1]<=b[1] for a,b in zip(ticks,ticks[1:]))
    assert len(set(x))==len(x) and all(0<=p<len(X) for p in x)
    order=np.flatnonzero(mask)[np.argsort(X[mask].mean(1),kind='stable')]
    _,rivals=v.proposals(X,mask)
    answers=[] if arm=='without_answers' else cases
    proof={p['step']:p for p in log['proofs']}
    assert len(proof)==len(log['proofs']) and all(1<=k<=len(x) for k in proof)
    snapshots=[mask.copy()]
    accepted=[0]
    merged=[0]
    it=iter(order)
    for step,r in enumerate(x,1):
        prev=snapshots[-1]
        assert next(k for k in it if prev[k])==r
        if step in proof:
            p=proof[step]
            mix=p['mixture']
            assert p['pivot']==r and all(q in rivals for q,m in mix)
            if arm=='single':
                chosen=rivals[np.argmax((np.sqrt(X[rivals])-1.05*np.sqrt(X[r])).min(1))]
                assert len(mix)==1 and mix[0][0]==chosen
            out=v.replay(X,prev,answers,[p])
            assert not out[r] and np.all(~out|prev)
            accepted.append(accepted[-1]+1)
            merged.append(merged[-1]+int(len(mix)>1))
        else:
            out=prev
            accepted.append(accepted[-1]); merged.append(merged[-1])
        snapshots.append(out)
        if step in STEPS:assert hashmask(out)==log['live'][str(step)]
    assert len(x)==N or all(not snapshots[-1][p] for p in it)
    if arm=='without_answers':assert not proof
    assert np.all(~known|snapshots[-1])
    for unit,limits in [('LP',STEPS),('ms',TIMES)]:
        for limit in limits:
            k=min(limit,len(x)) if unit=='LP' else sum(e<=limit*1e6 for e,t in ticks)
            out=snapshots[k]
            total,search=ticks[k-1] if k else (0,0)
            setup=log['preparation'] if k else 0
            row=dict(**info,arm=arm,budget_type=unit,budget=limit,attempted=k,accepted=accepted[k],multi=merged[k],
                    excluded=int(mask.sum()-out.sum()),witnesses=int(known.sum()),unresolved=int(out.sum()-known.sum()),
                    wall_ms=total/1e6,setup_ms=setup/1e6,search_ms=search/1e6,check_update_ms=(total-setup-search)/1e6,
                    **score(out,U))
            assert row['full']==1 and row['check_update_ms']>=0
            yield row


def process(dest):
    manifest=json.loads((dest/'metadata.json').read_text())
    for k,h in manifest['identity'].items():assert sha(Path(k).read_bytes())==h
    roster,mats=data()
    if manifest['smoke']:roster=roster[:2]
    users=dict(np.load(DATA/'evaluator_only.npz',allow_pickle=False))
    archived=load(DATA/'archived.json.gz')
    witness=load(dest/'witnesses.gz')
    recorded={r['case_id']:r for r in csv.DictReader((dest/'witnesses.csv').open())}
    cache={}; range_out=[];perf=[]; base=[]
    for index,o in enumerate(roster):
        h=o['matrix']; X=mats[h]; k=o['case_id']
        group='controlled' if o['city']=='Controlled' else 'rental'
        info={f:o[f] for f in ('case_id','n','city','truth','seed','profile')}
        info['group']=group
        if h not in cache:
            log=load(dest/('range_'+h[:16]+'.gz'))
            R,_,_=classify(X,log['log'])
            assert log['matrix']==h and hashmask(R)==log['mask'] and R.sum()==log['stats']['kept']
            cache[h]=R
            range_out.append(dict(matrix=h,city=o['city'],seed=o['seed'],**log['stats']))
        R=cache[h]
        choices=o['history']
        assert len(choices)==14 and len(v.weak(choices,len(X)))==14
        known,accord=lower(X,choices,witness[k])
        assert accord==witness[k] and hashmask(known)==recorded[k]['mask_hash']
        U=users[k]
        for t in choices:assert (U[t['i']]-U[t['j']])*t['answer']>1e-12
        for name,item in archived[k].items():
            y=np.unpackbits(np.frombuffer(base64.b64decode(item['mask']),dtype='u1'),bitorder='little')[:len(X)].astype(bool)
            assert len(y)==len(X)
            base.append(dict(**info,method='archive_'+name,stage_s=item['archived_stage_s'],**score(y,U)))
        base.append(dict(**info,method='verified_range',stage_s='',**score(R,U)))
        job=load(dest/('case_%02d.gz'%index))
        assert job['case']==k
        j=index%len(ARMS)
        assert [l['arm'] for l in job['logs']]==ARMS[j:]+ARMS[:j]
        for log in job['logs']:
            perf.extend(audit_arm(X,R,choices,log,known,U,info))
        if index%10==0:print('Rechecked',index+1,flush=True)
    print('Checked all',len(roster),'sessions and',len(perf),'timed prefixes.')
    return range_out,perf,base


def summarize(dest,write_new):
    ranges,rows,base=process(dest)
    summaries=[]; curves=[]; alpha=[]; comparisons=[]; controls=[]
    for subset in ['rental','rental_500','controlled']:
        within=lambda r:r['group']==subset or (subset=='rental_500' and r['group']=='rental' and r['n']==500)
        controls0=[r for r in base if within(r)]
        if not controls0:continue
        for method in sorted({r['method'] for r in controls0}):
            g=[r for r in controls0 if r['method']==method]
            controls.append(dict(scope=subset,method=method,cases=len(g),retained=sum(r['retained'] for r in g),
                    mean_fraction=mean(g,'fraction'),precision=mean(g,'precision'),recall=mean(g,'recall'),
                    full=sum(r['full'] for r in g),misses=sum(r['misses'] for r in g),mean_rows=mean(g,'retained')))
        sub=[r for r in rows if within(r)]
        for unit,budgets in [('LP',STEPS),('ms',TIMES)]:
            for b in budgets:
                prefix=[r for r in sub if r['budget_type']==unit and r['budget']==b]
                key=dict(scope=subset,budget_type=unit,budget=b)
                panels={a:[r for r in prefix if r['arm']==a] for a in ARMS}
                for a,g in panels.items():
                    excluded=sum(r['excluded'] for r in g)
                    avgcost=sum(r['wall_ms'] for r in g)
                    out=dict(**key,arm=a,cases=len(g),
                            **{'total_'+f:sum(r[f] for r in g) for f in ['n','attempted','accepted','multi','excluded','retained','witnesses','unresolved','targets','misses','full']},
                            **{'mean_'+f:mean(g,f) for f in ['retained','precision','recall','fraction','wall_ms','setup_ms','search_ms','check_update_ms']},
                            **{'median_'+f:med(g,f) for f in ['wall_ms','setup_ms','search_ms','check_update_ms']},
                            p95_ms=float(np.quantile([r['wall_ms'] for r in g],.95)),
                            pooled_break_even_ms=avgcost/excluded if excluded and unit=='LP' else '')
                    (summaries if unit=='LP' else curves).append(out)
                for ref in ('without_answers','single'):
                    p,q=panels['mixed'],panels[ref]
                    assert [r['case_id'] for r in p]==[r['case_id'] for r in q]
                    d=np.array([r['excluded']-s['excluded'] for r,s in zip(p,q)])
                    comparisons.append(dict(**key,left='mixed',reference=ref,eligible=len(d),more=int(sum(d>0)),same=int(sum(d==0)),less=int(sum(d<0)),gain=int(sum(d))))
                    if subset!='rental_500':
                        for city,truth in sorted({(r['city'],r['truth']) for r in p}):
                            eligible=[(r,s) for r,s in zip(p,q) if (r['city'],r['truth'])==(city,truth)]
                            pairs=[(r['alpha'],s['alpha']) for r,s in eligible if r['full'] and s['full']]
                            gap=np.array([x-y for x,y in pairs])
                            alpha.append(dict(**key,city=city,truth=truth,left='mixed',reference=ref,eligible=len(eligible),joint=len(pairs),
                                    left_alpha=statistics.mean(x for x,y in pairs) if pairs else '',
                                    ref_alpha=statistics.mean(y for x,y in pairs) if pairs else '',
                                    lower=int(sum(gap < -1e-12)),equal=int(sum(abs(gap)<=1e-12)),higher=int(sum(gap>1e-12))))
    for name,data0 in [('range',ranges),('cases',rows),('baselines',base),('summary',summaries),('time_prefixes',curves),
                       ('alpha_by_city_and_truth',alpha),('paired_counts',comparisons),('controls',controls)]:
        path=dest/(name+'.csv')
        if write_new:write(path,data0)
        else:
            with path.open() as f: old=list(csv.DictReader(f))
            assert len(old)==len(data0)
            for x,y in zip(old,data0):
                for k,value in y.items():
                    if isinstance(value,float):assert abs(float(x[k])-value)<=1e-10
                    else:assert x[k]==str(value)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run with assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    summarize(args.dest,args.write)
