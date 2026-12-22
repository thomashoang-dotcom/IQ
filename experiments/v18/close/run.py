"""Validate measured NYC close-pair interventions or repeat with --run --out PATH."""
from collect18 import *
from costs import historical,alpha,summaries,fixed_lps,outcomes,code
from audit17 import replay
import close as extra
from edge import examples
import argparse,csv,io,itertools

def check_ledger(out):
    design=json.loads((out/'design.json').read_bytes())
    assert design['sources']==sources() and design['threads']==1
    lookup=histories(out)
    X=old.fixture['X']
    v=engine.v
    bounds=v.bounds(X)
    cx=v.Checker(X,v.finish.cover(np.array(X)))
    pre=v.check.range_mask(read(ROOT/'cert23/measured/range.gz')['proofs'],bounds,int(np.array(X).min(1).argmax()))
    assert len(pre)==63
    records={}
    detail=[]
    for tag,h in lookup.items():
        proof=read(out/'proofs'/(tag+'.gz'))
        assert h==proof['history'] and tag==key(h)
        assert len(h) in (13,14) and all(0<=a<b<128 and z in (-1,1) for a,b,z in h)
        for policy,output in zip(POLICIES,['observed','protected']):
            r=proof[policy]
            assert r['arm']==policy
            hs=[h] if policy=='observed' else [h[:k]+h[k+1:] for k in range(len(h))]
            S,W,_=replay(X,bounds,cx,pre,hs,r)
            dead=sum(bool(t) for t in r['conflict'])
            fallback=int(policy=='observed' and dead>0)
            if fallback:
                assert not S and not W
                S=pre
            assert W<=S<=pre and S
            records[tag,output]=(S,W,r['seconds'],dead,fallback)
            detail.append(dict(history=tag,output=output,signed=len(h),branches=len(hs),
                proven_conflicts=dead,range_fallback=fallback,screen_s=r['screen'],row_LPs=r['tests'],
                transferred=r['transferred'],boxes=r['boxes'],refinements=r['refinements'],
                stage_s=r['seconds'],timed_rows=len(S),timed_open=len(S-W),ids=code(S),witnesses=code(W)))
    print('Checked 2 proofs per distinct signed history on',len(lookup),'histories.',flush=True)
    return records,detail

def score(out,primary,final):
    qdata=[];rows=[];empirical=[]
    for idx in range(36):
        X,w,p,y,probe,m,truth,seed=old.case(idx)
        ref=reference(idx)
        oracle=old.user(y)
        assert np.allclose(y,old.load(ROOT/'transfer/cases'/f'i{idx:02d}.json')['scores'],atol=1e-12,rtol=0)
        group=read(path(out,idx))
        run={(r['arm'],r['scenario']):r for r in group}
        assert len(group)==len(run)==9
        for a,s in itertools.product(ARMS,SCENARIOS):
            r=run[a,s]
            assert [r[k] for k in ('i','seed','truth','learner')]==[idx,seed,truth,m['learner']]
            H=r['transcript'];basecase=run[a,'clean'];H0=ref[a]['transcript']
            tag=key(usable(r))
            assert len(H)==len(r['pools'])==14 and r['charged_turns']==15 and r['range_questions']==1 and r['comparisons']==14
            assert len(r['fits'])==len(usable(r)) and not r['ties'] and not r['volunteered']
            assert r['last_fail']==r['fits'][-1]['nonconverged']
            assert all(.5<=v<=1.5 for v in r['p']) and min(r['w'])>=0 and abs(sum(r['w'])-1)<1e-12
            actual=iq.score_values(X,r['w'],r['p'])
            assert np.allclose(actual,r['point_scores'],rtol=0,atol=1e-12)
            assert np.flatnonzero(base.near(actual)).tolist()==r['point']['ids']
            assert set(r['point']['ids'])<=set(r['empirical']['ids'])
            assert abs(r['probe_rmse']-np.sqrt(np.mean((iq.score_values(probe,r['w'],r['p'])-iq.score_values(probe,w,p))**2)))<1e-12
            if s=='clean':
                assert H==H0 and all(r[z]['ids']==ref[a][z]['ids'] for z in ['point','empirical'])
            observed=set()
            first=0;changed=0
            rng=np.random.default_rng(m['learner']+47001)
            for t,(i,j,z) in enumerate(H,1):
                raw=r['pools'][t-1]
                pool={tuple(q) for q in raw}
                assert len(pool)==len(raw)==32 and pool.isdisjoint(observed) and (i,j) in pool
                assert all(0<=k<l<128 and eligible(X[k],X[l]) for k,l in pool)
                if a=='random':assert raw[rng.integers(len(raw))]==[i,j]
                observed.add((i,j))
                v=oracle(i,j)
                lo,hi=sorted([float(y[i]),float(y[j])])
                assert v in (-1,1) and hi>0 and abs(1.05*lo-hi)>1e-12
                trigger=1.05*lo>=hi
                if not first:
                    assert H0[t-1][:2]==[i,j] and raw==basecase['pools'][t-1]
                    if trigger:first=t
                expected=None if t==first and s=='abstain' else -v if t==first and s=='flip' else v
                assert z==expected
                delta=int([i,j]!=H0[t-1][:2])
                changed+=delta
                qdata.append(dict(index=idx,seed=seed,truth=truth,arm=a,condition=s,question=t,
                    a=i,b=j,truthful=v,recorded=z,close=int(trigger),opportunity=int(t==first),
                    changed=delta,pair_gap=(hi-lo)/hi,pool_index=raw.index([i,j])))
            assert first==r['first']==basecase['first']
            assert r['abstentions']==int(first>0 and s=='abstain')
            if not first:
                assert H==H0 and all(r[z]['ids']==ref[a][z]['ids'] for z in ['point','empirical'])
            fields=dict(dataset='NYC_2023',protocol='first',index=idx,seed=seed,truth=truth,arm=a,condition=s,
                history=tag,segment='trigger' if first else 'unreached',opportunity=first,intervened=int(s!='clean' and first>0),
                turns=15,signed=len(usable(r)),changed=changed,fallback=primary[tag,'observed'][-1])
            for k in ['point','empirical']:
                metrics=outcomes(y.tolist(),set(r[k]['ids']))
                assert r[k]['misses']==metrics['misses'] and r['target_size']==metrics['targets']
                empirical.append(dict(**fields,output=k,seconds=r[k+'_online_seconds'],fit_s=r['fit_seconds'],
                    probe_rmse=r['probe_rmse'],power_rmse=r['power_rmse'],weight_l1=r['weight_l1'],point_fail=r['point_fail'],
                    aux_final_fail=r['last_fail'],top1_hit=int(r['top1_hit']),regret=r['regret'],graph=r['graph'],**metrics))
            for k in ['observed','protected']:
                S,W,sec,n,fb=primary[tag,k]
                A,B,d,_,_=final[tag,k]
                assert W<=B<=A<=S and d>=sec
                v=outcomes(y.tolist(),A)
                if k=='protected' or s!='flip' or not first:assert v['full']
                if k=='observed' and (s=='clean' or not first):
                    refset=read(ROOT/'v16/selector/measured/proofs'/(tag+'.json.gz'))['record']
                    assert set(refset['kept'])==set(refset['seen']) and set(refset['kept'])<=A
                    if A==B:assert set(refset['kept'])==A
                if k=='protected' and not fields['fallback']:
                    # Verified witnesses of the observed branch survive a weak omission.
                    assert final[tag,'observed'][1]<=A
                rows.append(dict(**fields,output=k,timed_rows=len(S),timed_exact=int(not fb and S==W),
                    timed_open=len(S-W),timed_s=sec,extra_s=d-sec,final_s=d,exact=int(not fb and A==B),
                    unresolved=len(A-B),point_s=r['point_online_seconds'],**v))
    assert len(rows)==len(empirical)==648 and len(qdata)==4536
    return rows,empirical,qdata

def table(out,name,rows,write,fields=None):
    obj=list(rows)
    dest=out/(name+'.csv')
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=fields or list(obj[0]))
    writer.writeheader();writer.writerows(obj)
    if write:save(dest,stream.getvalue().encode())
    else:
        with dest.open(newline='') as f:
            assert list(csv.reader(f))==list(csv.reader(io.StringIO(stream.getvalue()))),name

def report(out,write=False):
    primary,proofs=check_ledger(out)
    extended,_,logs=extra.extend(out,primary,write and not (out/'secondary.gz').exists())
    print('Separate follow-up checks',len(logs),flush=True)
    data,estimates,questions=score(out,primary,extended)
    previous=historical()
    cases=data+previous
    summary=list(summaries(cases))
    for n,d in [('cases',cases),('summary',summary),('paired_alpha',alpha(cases)),('questions',questions),
              ('empirical',estimates),('histories',proofs),('fixed_lps',fixed_lps()),('edge',examples())]:
        table(out,n,d,write)
    table(out,'followup',logs,write,'history output row branch decision seconds boxes empty_rival_trials'.split())
    for r in summary:
        if r['protocol']=='first' and r['status']=='all' and r['segment']!='all':
            print(*(r[k] for k in ['arm','condition','segment','sessions','changed','obs_full','obs_misses','obs_lost_favorite','obs_lost_all','fallbacks','prot_full','prot_exact']))
    print('Recomputed outcomes on both intervention policies and all clean controls.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--verify',action='store_true')
    action.add_argument('--run',action='store_true')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--workers',type=int,choices=[1,2,3],default=2)
    args=parser.parse_args()
    dest=args.out.resolve() if args.out else HOME/'measured'
    if args.run:
        if not args.out or dest.is_relative_to(HOME):parser.error('Specify an external output directory.')
        generate(dest,args.workers)
    report(dest,args.run)
