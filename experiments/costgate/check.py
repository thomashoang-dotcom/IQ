"""Audit decisions, prompt identities, masks and summary arithmetic without timing new operations."""
from run import *
from report import score

def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def compare(path,items,write):
    if write:savecsv(path,items)
    assert read(path)==[{k:str(v) for k,v in r.items()} for r in items],path
def load(path):return json.loads(path.read_text())

def audit(dest,write=False,deep=False):
    env=load(dest/'environment.json')
    assert env['files']==identity() and env['threads']==len(env['cpu'])==1
    if deep:
        sets,mats,masks=inputs()
    else:
        obs,mats=b.data()
        sets={(o['seed'],o['n'],o['truth']):o for o in obs if o['city']=='London' and o['n'] in (10000,15000)}
        masks={}
    base={r['case_id']:r for r in read(B/'results'/'baselines.csv') if r['method']=='verified_range'}
    verified={r['case_id']:r for r in read(B/'results'/'cases.csv') if r['arm']=='mixed' and r['budget_type']=='LP' and int(r['budget'])==K}
    if deep:U=dict(np.load(b.DATA/'evaluator_only.npz',allow_pickle=False))
    expected={}
    def certify(o,proofs):
        q=o['case_id']
        if deep:
            h=o['matrix']
            X=mats[h];R=masks[h]
            F=v.replay(X,R,o['history'],proofs)
            for x in o['history']: assert (U[q][x['i']]-U[q][x['j']])*x['answer']>1e-12
            for k,M in enumerate([R,F]):
                a=score(M,U[q]); assert a['full']==1
                expected[q,k]={k:str(y) for k,y in a.items()}
        else:
            expected[q,0]=base[q];expected[q,1]=verified[q]
        assert all(int(expected[q,s]['full'])==1 and int(expected[q,s]['misses'])==0 for s in (0,1))
    cal=load(dest/'calibration.json')
    assert len(cal)==18
    compare(dest/'calibration.csv',[{k:v for k,v in r.items() if k!='proofs'} for r in cal],False)
    for seed in SEEDS:
        for truth in ['linear','nonlinear']:
            o=sets[seed,10000,truth];q=o['case_id']
            r=[row for row in cal if row['case_id']==q]
            assert sorted(z['rep'] for z in r)==[1,2,3]
            certify(o,next(z for z in r if z['rep']==1)['proofs'])
            for z in r:
                assert z['seed']==seed and z['ms']>0
                assert z['mask']==expected[q,1]['mask'] and z['before']==int(expected[q,0]['retained']) and z['after']==int(expected[q,1]['retained'])
    trials=[];digest={};verified_proofs={}
    for i in range(3):
      for seed in rotate(SEEDS,i):
        packet=load(dest/f'run_{seed}_{i+1}.json')
        assert verified_proofs.setdefault(seed,packet['proofs'])==packet['proofs']
        a,d=[sets[seed,15000,x] for x in ('linear','nonlinear')]
        assert a['matrix']==d['matrix'] and a['history']==d['history']
        if i==0:
            for o in [a,d]:certify(o,packet['proofs'])
        t,f=prediction(cal,seed)
        assert len(packet['trials'])==9
        for r in packet['trials']:
            arm=r['arm'];use=r['verification']
            assert r['seed']==seed and r['rep']==i+1 and r['plan'] in PLANS
            assert r['estimate_verify_ms']==t and r['estimate_fraction']==f
            assert rotate(METHODS,i+SEEDS.index(seed)+PLANS.index(r['plan']))[r['position']-1]==arm
            assert abs(r['estimate_saving_ms']-r['probe_ms']*r['range_rows']*f/S)<1e-8
            assert use==int((arm=='verify') or (arm=='policy' and r['estimate_saving_ms']>t))
            assert (r['probe_ms']>0)==(arm=='policy') and r['decision_ms']>=r['probe_ms']>=0
            assert abs(r['decision_ms']+r['mask_ms']+r['work_ms']-r['total_ms'])<1e-7
            assert r['work_ms']>0 and r['mask_ms']>=0
            for o in [a,d]:
                q=o['case_id'];ref=expected[q,use]
                assert r['range_rows']==int(expected[q,0]['retained'])
                assert r['kept']==int(ref['retained']) and r['mask_hash']==ref['mask']
            h=r['distance_hash'];assert len(h)==64 and digest.setdefault((seed,r['plan'],use),h)==h
            trials.append(r)
    compare(dest/'trials.csv',trials,False)
    assert len(trials)==81 and len(digest)==18
    cases=[]
    for r in trials:
        for truth in ['linear','nonlinear']:
            o=sets[r['seed'],15000,truth]
            q=o['case_id']
            s=expected[q,r['verification']]
            cases.append(dict(dataset='London',truth=truth,case_id=q,seed=r['seed'],rep=r['rep'],
                       plan=r['plan'],arm=r['arm'],verification=r['verification'],n=15000,epsilon=0.05,
                       range_responses=1,comparisons=len(o['history']),ties=sum(x['answer']==0 for x in o['history']),
                       volunteered=0,targets=s['targets'],retained=s['retained'],fraction=s['fraction'],
                       precision=s['precision'],recall=s['recall'],full=s['full'],misses=s['misses'],alpha=s['alpha'],mask=s['mask']))
    compare(dest/'cases.csv',cases,write)
    summaries=[];dist=[];alpha=[];comparison=[];diagnostic=[]
    for plan in PLANS:
        subtotals={}
        for arm in METHODS:
            obs=[r for r in trials if r['arm']==arm and r['plan']==plan]
            times=[]; groups=[]
            for seed in SEEDS:
                g=[r for r in obs if r['seed']==seed]
                assert sorted(r['position'] for r in g)==[1,2,3]
                groups.append(g)
                times.append(statistics.median(r['total_ms'] for r in g))
                dist.append(dict(plan=plan,seed=seed,arm=arm,median_total_ms=times[-1],calls=sum(r['verification'] for r in g),
                            median_decision_ms=statistics.median(r['decision_ms'] for r in g),median_mask_ms=statistics.median(r['mask_ms'] for r in g),median_work_ms=statistics.median(r['work_ms'] for r in g),
                            range_rows=g[0]['range_rows'],kept_per_run='|'.join(str(r['kept']) for r in g)))
            subtotals[arm]=times
            summaries.append(dict(plan=plan,arm=arm,distinct_inputs=3,repetitions=3,verifications=sum(r['verification'] for r in obs),sum_medians_ms=sum(times),
                median_decision_ms=statistics.median(r['decision_ms'] for r in obs),total_ms_1=sum(r['total_ms'] for r in obs if r['rep']==1),
                total_ms_2=sum(r['total_ms'] for r in obs if r['rep']==2),total_ms_3=sum(r['total_ms'] for r in obs if r['rep']==3),
                faster_than_skip=sum(x<y for x,y in zip(times,subtotals['skip']))))
        # Post-run diagnostic. Retain the actual choices, price each branch at
        # its unconditional median, and charge the observed decision overhead.
        # The resulting costs are estimates, never measured policy times.
        for seed,skip,verify in zip(SEEDS,subtotals['skip'],subtotals['verify']):
            policy=[r for r in trials if r['seed']==seed and r['plan']==plan and r['arm']=='policy']
            assert len(policy)==3
            estimated=statistics.mean((verify if r['verification'] else skip)+r['decision_ms'] for r in policy)
            diagnostic.append(dict(plan=plan,seed=seed,skip_median_ms=skip,verify_median_ms=verify,
                calls=sum(r['verification'] for r in policy),decisions_agree_faster_median=sum(r['verification']==(verify<skip) for r in policy),
                mean_decision_ms=statistics.mean(r['decision_ms'] for r in policy),repriced_policy_ms=estimated,
                estimated_regret_ms=estimated-min(skip,verify)))
        for control,arm in [('skip','policy'),('verify','policy'),('skip','verify')]:
            clocks={}
            for name in (control,arm):
                clocks[name]={(r['seed'],r['rep']):r['total_ms'] for r in trials if r['plan']==plan and r['arm']==name}
            paired=[clocks[control][k]-clocks[arm][k] for k in clocks[control]]
            assert len(paired)==9
            a=sum(subtotals[arm]);c=sum(subtotals[control])
            comparison.append(dict(plan=plan,arm=arm,control=control,
                 saving_sum_medians_ms=c-a,saving_sum_medians_pct=(1-a/c)*100,
                 faster_medians_out_of_3=sum(x<y for x,y in zip(subtotals[arm],subtotals[control])),
                 faster_blocks_out_of_9=sum(z>0 for z in paired),median_block_saving_ms=statistics.median(paired),
                 min_block_saving_ms=min(paired),max_block_saving_ms=max(paired)))
        for truth in ['linear','nonlinear']:
            for use in [0,1]:
                for rep in (1,2,3):
                    g=[r for r in trials if r['arm']=='policy' and r['plan']==plan and r['rep']==rep]
                    pairs=[]
                    for r in g:
                        q=sets[r['seed'],15000,truth]['case_id']
                        pairs.append((float(expected[q,r['verification']]['alpha']),float(expected[q,use]['alpha'])))
                    assert len(pairs)==3
                    delta=[a-b for a,b in pairs]
                    alpha.append(dict(dataset='London',truth=truth,plan=plan,rep=rep,control='verify' if use else 'skip',eligible=3,joint=3,
                         policy_alpha=statistics.mean(a for a,b in pairs),control_alpha=statistics.mean(b for a,b in pairs),
                         lower=sum(v < -1e-12 for v in delta),tied=sum(abs(v)<=1e-12 for v in delta),higher=sum(v > 1e-12 for v in delta)))
    compare(dest/'paired_alpha.csv',alpha,write)
    compare(dest/'comparisons.csv',comparison,write)
    compare(dest/'diagnostic.csv',diagnostic,write)
    compare(dest/'per_input.csv',dist,write)
    compare(dest/'summary.csv',summaries,write)
    print('81 invocations, 3 distinct inputs, 6 users, all prompt identities, decisions, hashes and timing totals checked.')
    print('Calibration search total in ms:',sum(z['ms'] for z in cal))
    for r in summaries:print(r['plan'],r['arm'],r['verifications'],round(r['sum_medians_ms']/1000,3))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path,nargs='?',default=HERE/'results')
    p.add_argument('--write',action='store_true');p.add_argument('--deep',action='store_true')
    args=p.parse_args();audit(args.dest,args.write,args.deep)
