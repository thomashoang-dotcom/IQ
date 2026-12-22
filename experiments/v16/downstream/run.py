"""Execute or audit the v16 London reporting comparison.

Run this file as a script, from any working directory. It launches no subprocess.
"""
import argparse,io,statistics as st
from collections import defaultdict
from measure import (SEEDS,STAGES,ARMS,PLANS,REPS,SAMPLE,ROOT,
                     np,sha,hashmask,b,report,cKDTree,key,inputs,simulator,
                     identity,run,pr,csv,json,Path)
if not __debug__:
    raise RuntimeError("Use assertions.")
median=st.median
def csv_check(p,rows,write):
    buf=io.StringIO()
    cols=list(dict.fromkeys(f for row in rows for f in row))
    w=csv.DictWriter(buf,fieldnames=cols,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if write:
        temp=p.with_suffix('.tmp')
        temp.write_text(buf.getvalue())
        temp.replace(p)
    assert p.read_text()==buf.getvalue(),p.name

def observe(out,write=False,reps=REPS):
    obs,mats,U=inputs()
    assert json.loads((out/'environment.json').read_text())['sources']==identity()
    rows=[]; perfit=[]; distance_checks={}; cached={}; verified={}
    def range_check(X,o,lo,log):
        tag=(o['matrix'],lo,sha(json.dumps(log,sort_keys=True).encode()))
        if tag not in cached:
            R,_,s=pr.classify(X,lo,log)
            assert s['unresolved']==0
            cached[tag]=R
        return cached[tag]

    def proofs(X,o,lo,R,h,record):
        tag=(o['matrix'],lo,hashmask(R),sha(json.dumps([h,record],sort_keys=True).encode()))
        if tag not in verified:
            verified[tag]=pr.replay(X,R,h,lo,record)
        return verified[tag]

    trial_map=defaultdict(list)
    for seed in SEEDS:
        o=obs[seed,5000]
        co=obs[SEEDS[(SEEDS.index(seed)+1)%3],1000]
        X=mats[o['matrix']];cx=mats[co['matrix']]
        panel,scores=simulator(seed,X,o['history'],U[seed,5000])
        fits=json.loads((out/f'fits_{seed}.json').read_text())
        assert len(fits)==4 and fits[0]==fits[1]
        seen={}
        for i,f in enumerate(fits):
            assert f['history']==panel[i] and len(panel[i])==14
            assert len(set(tuple(sorted((q['i'],q['j']))) for q in f['history']))==14
            assert f['turns']==15 and f['volunteered']==0
            lo=f['lower']; assert lo==(.5 if i!=3 else 1.) and f['upper']==1.5
            w=np.array(f['weights']);p=np.array(f['powers'])
            assert np.all(w>0) and np.isclose(w.sum(),1.) and np.all((p>=lo)&(p<=1.5))
            if key(o,f) in seen:continue
            Y=X**p*np.sqrt(w)
            selected=(np.arange(len(X))%239==0)
            test=report(Y,selected,cKDTree(Y))
            # Recompute the first eight distances excluding the query from scratch.
            for k,d in zip(np.flatnonzero(selected),test):
                actual=np.sort(np.linalg.norm(Y[np.arange(len(X))!=k]-Y[k],axis=1))[:8]
                assert np.allclose(actual,d,rtol=1e-12,atol=1e-12)
            seen[key(o,f)]=True
        assert len(seen)==(2 if seed==73139 else 3)
        for rep in range(reps):
            for plan in PLANS:
                for arm in ARMS:
                    obj=b.load(out/f'{seed}_{rep}_{plan}_{arm}.gz')
                    assert len(obj)==4
                    answers={};ranges={};calib={}
                    for i,(r,e) in enumerate(obj):
                        stage=STAGES[i];f=fits[i];lo=f['lower']
                        assert (r['seed'],r['rep'],r['plan'],r['arm'],r['stage'])==(seed,rep+1,plan,arm,stage)
                        assert r['total_ns']>0
                        cache=key(o,f)
                        if cache in answers:
                            assert r['cache']=='answer' and e=={}
                            mask,digest=answers[cache]
                            assert r['distances']==digest
                        else:
                            if arm=='all':
                                R=np.ones(len(X),dtype=bool)
                                assert r['cache']=='none' and r['range_ns']==0
                            elif lo in ranges:
                                R=ranges[lo]
                                assert r['cache']=='range' and r['range_ns']==0
                            else:
                                assert r['cache']=='miss' and r['range_ns']>0
                                R=range_check(X,o,lo,e['range']['log'])
                                assert e['range']['stats']['unresolved']==0
                                ranges[lo]=R
                            assert r['range_rows']==int(R.sum())
                            use=arm=='verify'
                            if arm=='adaptive':
                                assert r['probe_ns']>0 and r['decision_ns']>=r['probe_ns']
                                assert len(e['sample_distances'])==64
                                if lo not in calib:
                                    c=e['calibration']
                                    Rc=range_check(cx,co,lo,c['log'])
                                    Mc=proofs(cx,co,lo,Rc,co['history'],c['obj'])
                                    assert int(Rc.sum())==c['range_rows'] and int(Mc.sum())==c['kept']
                                    fraction=1-float(Mc.sum())/int(Rc.sum())
                                    assert 0<r['predicted_cost_ns']<=r['calibration_ns']
                                    calib[lo]=(fraction,r['predicted_cost_ns'])
                                else:assert r['calibration_ns']==0
                                assert calib[lo]==(r['predicted_fraction'],r['predicted_cost_ns'])
                                use=(r['probe_ns']*int(R.sum())*r['predicted_fraction']/SAMPLE>r['predicted_cost_ns'])
                            else:
                                assert r['probe_ns']==r['calibration_ns']==0
                            assert bool(r['verify_used'])==bool(use)==(r['verify_ns']>0)
                            mask=proofs(X,o,lo,R,f['history'],e['proof']) if use else R
                            component=sum(r[field+'_ns'] for field in ['range','calibration','transform','index','decision','verify','report','finish'])
                            assert component<=r['total_ns']
                            answers[cache]=(mask,r['distances'])
                        assert hashmask(mask)==r['mask'] and int(mask.sum())==r['retained']
                        assert len(r['distances'])==64
                        tag=plan,cache,r['mask']
                        assert distance_checks.setdefault(tag,r['distances'])==r['distances']
                        gaps=scores[i].max()-1.05*scores[i]
                        targets=gaps<=1e-12
                        assert np.all(mask[targets])
                        row=dict(seed=seed,stage=stage,plan=plan,arm=arm,truth='nonlinear' if i==2 else 'linear',
                                 matrix=o['matrix'],lo=lo,hi=1.5,turns=f['turns'],targets=int(targets.sum()),
                                 misses=0,recall=1.,precision=float(targets.sum()/mask.sum()),
                                 fraction=float(mask.mean()),**{k:v for k,v in r.items() if k not in ['seed','stage','arm','plan']})
                        # Every matched arm covers above. No value is assigned on a miss.
                        row['alpha']=float(np.max(gaps[mask&~targets],initial=0))
                        row['total_ms']=r['total_ns']/1e6
                        rows.append(row)
                        trial_map[seed,stage,plan,arm].append(row)
        for stage in STAGES:
            for plan in PLANS:
                for arm in ARMS:
                    g=trial_map[seed,stage,plan,arm]
                    assert len(g)==reps
                    perfit.append(dict(seed=seed,stage=stage,plan=plan,arm=arm,trials=reps,
                        cache=g[0]['cache'],retained_median=median(r['retained'] for r in g),
                        calls=sum(r.get('verify_used',0) for r in g),
                        median_ms=median(r['total_ms'] for r in g),
                        **{name+'_ms':median(r.get(name+'_ns',0) for r in g)/1e6 for name in
                           ['calibration','range','transform','index','decision','probe','verify','report']}))
    assert len(rows)==3*reps*2*4*4
    totals=[]
    for stage in (*STAGES,'new_distinct'):
        for plan in PLANS:
            for arm in ARMS:
                group=[r for r in perfit if r['plan']==plan and r['arm']==arm and
                         (r['stage']==stage or stage=='new_distinct' and r['stage']=='new' and r['cache']!='answer')]
                totals.append(dict(stage=stage,plan=plan,arm=arm,seeds=len(group),trials=len(group)*reps,
                    verifications=sum(r['calls'] for r in group),answer_cache_hits=sum(r['cache']=='answer' for r in group),
                    sum_median_ms=sum(r['median_ms'] for r in group),median_ms=median(r['median_ms'] for r in group),
                    mean_kept=sum(r['retained_median'] for r in group)/len(group)))
    paired=[]
    for stage in ('cold','new','change'):
        for a in ('all','range'):
            def slack(seed,arm):
                g=[r for r in rows if r['seed']==seed and r['stage']==stage and r['arm']==arm]
                assert len(g)==2*reps and len(set(r['mask'] for r in g))==1
                return g[0]['alpha']
            left=[slack(seed,'verify') for seed in SEEDS]
            right=[slack(seed,a) for seed in SEEDS]
            diffs=[l-r for l,r in zip(left,right)]
            paired.append(dict(dataset='London',stage=stage,truth='nonlinear' if stage=='new' else 'linear',
                               left='verify',right=a,eligible=len(SEEDS),joint=len(diffs),
                               lower=sum(d < -1e-12 for d in diffs),tie=sum(abs(d)<=1e-12 for d in diffs),
                               higher=sum(d > 1e-12 for d in diffs),left_mean=st.mean(left),right_mean=st.mean(right)))
    csv_check(out/'paired_alpha.csv',paired,write)
    csv_check(out/'trials.csv',rows,write)
    csv_check(out/'per_input.csv',perfit,write)
    csv_check(out/'summary.csv',totals,write)
    print(len(rows),'requests checked,',len(cached),'range proofs and',len(verified),'verification records replayed.')
    for row in totals:print(row['stage'],row['plan'],row['arm'],round(row['sum_median_ms'],3),row['verifications'])

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--run',action='store_true')
    cli.add_argument('--out',type=Path,help='Separate destination for a fresh run or an existing directory to check.')
    args=cli.parse_args()
    dest=args.out.resolve() if args.out else ROOT/'measured'
    if args.run:
        if args.out is None or dest.is_relative_to(ROOT):cli.error('Supply --out outside this module for fresh trials.')
        run(dest)
    observe(dest,write=args.run)
