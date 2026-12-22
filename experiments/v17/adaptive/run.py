"""Check, reproduce or summarize adaptive simulated reply changes."""
from inference import *
import close,parity,zero
from audit17 import replay
from statistics import mean,median
from collections import defaultdict
import argparse,csv,io,itertools,math

SCENARIOS=('clean','flip','abstain')
OUTPUTS=('point','empirical','observed','protected')
FAMILIES=('linear','nonlinear')
TOL=1e-12

def audit(out):
    cfg=json.loads((out/'design.json').read_bytes())
    assert cfg['plan']==json.loads(json.dumps(PLAN))
    for file,digest in cfg['sources'].items():
        assert digest==sha((ROOT/file).read_bytes()),file
    spec=json.loads((out/'membership.json').read_bytes())
    lookup=cases(out)
    assert spec['inputs']==files(out) and list(lookup)==spec['jobs']
    X=old.fixture['X']
    v=engine.v
    V=v.bounds(X)
    cx=v.Checker(X,v.finish.cover(np.array(X)))
    prior=v.check.range_mask(read(ROOT/'cert23/measured/range.gz')['proofs'],V,int(np.array(X).min(1).argmax()))
    assert len(prior)==63
    judges={}
    for tag,h in lookup.items():
        data=read(out/'proofs'/(tag+'.gz'))
        assert data['history']==h
        assert len(h) in (13,14) and all(0<=a<b<128 and s in (-1,1) for a,b,s in h)
        for policy,output in zip(POLICIES,OUTPUTS[2:]):
            r=data[policy]
            assert r['arm']==policy
            bs=[h] if policy=='observed' else [h[:i]+h[i+1:] for i in range(len(h))]
            S,W,_=replay(X,V,cx,prior,bs,r)
            conflicts=sum(bool(t) for t in r['conflict'])
            fallback=policy=='observed' and conflicts>0
            if fallback:
                assert not S and not W
                S=prior
            assert W<=S<=prior and S
            judges[tag,output]=(S,W,r['seconds'],conflicts,int(fallback))
    print('Replayed both checks on',len(lookup),'distinct histories.',flush=True)
    return judges

def rowset(out,judges):
    rows=[]
    gaps=[]
    uniq=set()
    for i,arm,condition,r in stream(out):
        assert arm in ARMS and condition in SCENARIOS and (i,arm,condition) not in uniq
        uniq.add((i,arm,condition))
        X,w,p,y,probe,m,truth,seed=old.case(i)
        oracle=old.user(y)
        T=set(np.flatnonzero(base.near(y)).tolist())
        assert T==set(np.flatnonzero(1.05*y>=max(y)).tolist())
        assert min(abs(max(y)-1.05*y))>TOL
        assert r['target_size']==len(T) and r['charged_turns']==15 and r['range_questions']==1 and r['comparisons']==14
        assert r['ties']==r['volunteered']==0 and r['abstentions']==int(condition=='abstain')
        H0=reference(i)[arm]['transcript']
        H=r['transcript']
        assert H[:2]==H0[:2] and H[2][:2]==H0[2][:2]
        assert len(H)==len({(a,b) for a,b,_ in H})==14
        if condition!='clean':
            assert [r[k] for k in ('i','seed','truth','learner')]==[i,seed,truth,m['learner']]
        count=0
        for j,(a,b,response) in enumerate(H,1):
            z=oracle(a,b)
            assert z in (-1,1) and 0<=a<b<len(X) and eligible(X[a],X[b])
            expected=None if j==3 and condition=='abstain' else -z if j==3 and condition=='flip' else z
            assert expected==response
            changed=H0[j-1][:2]!=[a,b]
            count+=changed
            lo,hi=sorted([float(y[a]),float(y[b])])
            assert hi>0 and abs(1.05*lo-hi)>TOL
            gaps.append(dict(dataset='NYC_2023',index=i,truth=truth,seed=seed,arm=arm,condition=condition,
                             question=j,a=a,b=b,truthful=z,recorded=response,pair_changed=int(changed),
                             gap=(hi-lo)/hi,close=int(1.05*lo>=hi)))
        tag=key(usable(r))
        assert len(r['fits'])==len(usable(r))
        assert r['last_fail']==r['fits'][-1]['nonconverged']
        assert all(.5<=v<=1.5 for v in r['p']) and min(r['w'])>=0 and abs(sum(r['w'])-1)<TOL
        scores=iq.score_values(X,r['w'],r['p'])
        assert np.allclose(r['point_scores'],scores,rtol=0,atol=TOL)
        assert np.flatnonzero(base.near(scores)).tolist()==r['point']['ids']
        assert set(r['point']['ids'])<=set(r['empirical']['ids'])
        assert abs(r['probe_rmse']-np.sqrt(np.mean((iq.score_values(probe,r['w'],r['p'])-iq.score_values(probe,w,p))**2)))<TOL
        for output in OUTPUTS:
            if output in ('observed','protected'):
                S,W,seconds,n_conflict,fallback=judges[tag,output]
                unresolved=len(S-W)
                exact=int(not unresolved and not fallback)
                if output=='protected' or condition!='flip':
                    assert T<=S
                if condition=='clean' and output=='observed':
                    ref=read(ROOT/'v16/selector/measured/proofs'/(tag+'.json.gz'))['record']
                    assert set(ref['seen'])==set(ref['kept']) and set(ref['kept'])<=S
                    assert not exact or set(ref['seen'])==S
                total=r['point_online_seconds']+seconds
            else:
                S=set(r[output]['ids'])
                assert S and all(0<=x<128 for x in S)
                assert len(T-S)==r[output]['misses']
                W=unresolved=exact=n_conflict=fallback=None
                seconds=total=r[output+'_online_seconds']
            tp=len(T&S)
            miss=sorted(T-S)
            alpha='' if miss else max([0.]+[float(max(y)-1.05*y[x]) for x in S-T])
            rows.append(dict(dataset='NYC_2023',index=i,seed=seed,truth=truth,arm=arm,condition=condition,output=output,
                history=tag,turns=15,abstentions=r['abstentions'],signed_replies=len(usable(r)),changed_questions=count,
                size=len(S),fraction=len(S)/128,targets=len(T),misses=len(miss),full=int(not miss),
                precision=tp/len(S),recall=tp/len(T),f1=2*tp/(len(S)+len(T)),alpha=alpha,
                reason='missed_target' if miss else '',exact=exact,witnessed=len(W) if W!=None else None,
                unresolved=unresolved,conflicts=n_conflict,range_fallback=fallback,stage_s=seconds,
                point_s=r['point_online_seconds'],fit_s=r['fit_seconds'],sum_s=total,probe_rmse=r['probe_rmse'],
                weight_l1=r['weight_l1'],power_rmse=r['power_rmse'],top1_hit=int(r['top1_hit']),regret=r['regret'],
                final_aux_fail=r['last_fail'],missed_ids=' '.join(map(str,miss)),ids=' '.join(map(str,sorted(S)))))
    assert len(uniq)==324 and len(rows)==1296 and len(gaps)==4536
    return rows,gaps

def summaries(data):
    groups=defaultdict(list)
    for r in data:
        for truth in ('both',r['truth']):
            groups[truth,r['condition'],r['arm'],r['output']].append(r)
    for (truth,sc,arm,output),g in sorted(groups.items()):
        assert len(g)==(36 if truth=='both' else 18)
        item=dict(dataset='NYC_2023',truth=truth,condition=sc,arm=arm,output=output,
                  sessions=len(g),histories=len({r['history'] for r in g}),sessions_changed=sum(r['changed_questions']>0 for r in g))
        for field in ('targets','misses','full','exact','witnessed','unresolved','range_fallback','final_aux_fail','top1_hit','changed_questions'):
            item[field]=sum(r[field] for r in g) if g[0][field] is not None else None
        for field in ('size','fraction','precision','recall','f1','probe_rmse','weight_l1','power_rmse','regret'):
            item['mean_'+field]=mean(r[field] for r in g)
        for field in ('stage_s','point_s','fit_s','sum_s'):
            item['median_'+field]=median(r[field] for r in g)
        yield item

def gap_summaries(data):
    groups=defaultdict(list)
    for r in data:
        for truth in ('both',r['truth']):
            groups[truth,r['condition'],r['arm']].append(r)
    for (truth,sc,arm),g in sorted(groups.items()):
        ids=set(r['index'] for r in g)
        def multiple(test):return sum(sum(test(r) for r in g if r['index']==i)>=2 for i in ids)
        yield dict(dataset='NYC_2023',truth=truth,condition=sc,arm=arm,pairs=len(g),sessions=len(ids),close=sum(r['close'] for r in g),
                   median_gap=median(r['gap'] for r in g),multiple_close=multiple(lambda r:r['close']),multiple_1pct=multiple(lambda r:r['gap']<=.01))

def paired(rows):
    masks={(r['truth'],r['seed'],r['condition'],r['arm'],r['output']):r for r in rows}
    groups=[]
    for c,a in itertools.product(SCENARIOS,ARMS):
        groups.append(((c,a,'protected'),(c,a,'observed')))
        if c!='clean':
            for o in OUTPUTS:groups.append(((c,a,o),('clean',a,o)))
    for c,o in itertools.product(SCENARIOS,OUTPUTS):
        for b in ('reinforce','random'):groups.append(((c,'entropy',o),(c,b,o)))
    for truth,(l,r) in itertools.product(FAMILIES,groups):
        pop=[(masks[truth,seed,*l],masks[truth,seed,*r]) for seed in old.design['seeds']]
        good=[(a['alpha'],b['alpha']) for a,b in pop if a['full'] and b['full']]
        diff=[a-b for a,b in good]
        yield dict(dataset='NYC_2023',truth=truth,left='_'.join(l),right='_'.join(r),eligible=len(pop),joint=len(good),
                   left_mean=mean(a for a,b in good) if good else None,right_mean=mean(b for a,b in good) if good else None,
                   lower=sum(x< -TOL for x in diff),tied=sum(abs(x)<=TOL for x in diff),higher=sum(x>TOL for x in diff))

def report(out,write=False):
    parity.verify(out)
    primary=audit(out)
    data,gaps=rowset(out,primary)
    extended,extras,logs=close.extend(out,primary,write)
    zero.inspect(out)
    secondary,_=rowset(out,extended)
    for a in secondary:
        a['extra_s']=extras.get((a['history'],a['output']))
    print('Secondary stage',len(logs),'branches checked. Output counts apply to the primary run below.')
    summaries_list=list(summaries(data))
    for n,rows in [('cases',data),('secondary_cases',secondary),('secondary_summary',list(summaries(secondary))),('secondary_alpha',list(paired(secondary))),('questions',gaps),('summary',summaries_list),('gaps',list(gap_summaries(gaps))),('paired_alpha',list(paired(data)))]:
        f=out/(n+'.csv')
        buff=io.StringIO()
        wr=csv.DictWriter(buff,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
        if write:save(f,buff.getvalue().encode())
        else:assert list(csv.reader(io.StringIO(buff.getvalue())))==list(csv.reader(f.open())),n
    logs_file=out/'secondary_checks.csv'
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames='history output row branch decision seconds boxes empty_rival_trials'.split())
    writer.writeheader()
    writer.writerows(logs)
    if write:save(logs_file,buffer.getvalue().encode())
    else:assert list(csv.reader(io.StringIO(buffer.getvalue())))==list(csv.reader(logs_file.open()))
    for r in summaries_list:
        if r['truth']=='both' and r['output'] in OUTPUTS[2:]:
            print(r['condition'],r['arm'],r['output'],'covered',r['full'],'exact',r['exact'],'misses',r['misses'],
                  'unresolved',r['unresolved'],'fallback',r['range_fallback'],'mean rows',round(r['mean_size'],3),
                  'changed',r['sessions_changed'],'median seconds',round(r['median_stage_s'],3))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    op=cli.add_mutually_exclusive_group(required=True)
    op.add_argument('--run',action='store_true')
    op.add_argument('--verify',action='store_true')
    cli.add_argument('--out',type=Path)
    cli.add_argument('--workers',type=int,choices=[1,2],default=2)
    args=cli.parse_args()
    out=args.out.resolve() if args.out else HERE/'measured'
    if args.run:
        if not args.out or out.is_relative_to(HERE):cli.error('Choose an external --out path')
        generate(out,args.workers)
        prove(out,args.workers)
        parity.regenerate(out,args.workers)
    report(out,args.run)
