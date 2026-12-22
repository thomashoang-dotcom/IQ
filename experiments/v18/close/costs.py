"""Paired session summaries for the renewed and historical interventions."""
from statistics import mean,median
from collections import defaultdict
from pathlib import Path
import json,csv,itertools
HOME=Path(__file__).resolve().parent
ROOT=HOME.parents[1]
TOL=1e-12
ARMS=('random','reinforce','entropy')
SCENARIOS=('clean','flip','abstain')

def csv_rows(f):
    with f.open(newline='') as stream:return list(csv.DictReader(stream))
def unpack(s):return set(map(int,s.split()))
def code(ids):return ' '.join(map(str,sorted(ids)))
def outcomes(scores,ids):
    best=max(scores)
    T={i for i,y in enumerate(scores) if 1.05*y>=best}
    assert T=={i for i,y in enumerate(scores) if best-1.05*y<=TOL}
    fav={i for i,y in enumerate(scores) if y==best}
    assert ids and ids<=set(range(len(scores)))
    miss=T-ids
    tp=len(ids&T)
    slack=None if miss else max([0.]+[best-1.05*scores[i] for i in ids-T])
    return dict(rows=len(ids),fraction=len(ids)/len(scores),targets=len(T),misses=len(miss),
        lost_favorite=int(not fav&ids),lost_all=int(not tp),full=int(not miss),
        best_loss=1.-max(scores[i] for i in ids)/best,
        precision=tp/len(ids),recall=tp/len(T),f1=2*tp/(len(T)+len(ids)),alpha=slack,
        reason='missed_target' if miss else '',missed_ids=code(miss),ids=code(ids))

def historical():
    archive=ROOT/'v17/adaptive/measured'
    keys=lambda r:(int(r['index']),r['arm'],r['condition'],r['output'])
    timed={keys(r):r for r in csv_rows(archive/'cases.csv') if r['output'] in ('observed','protected')}
    final={keys(r):r for r in csv_rows(archive/'secondary_cases.csv') if r['output'] in ('observed','protected')}
    qs={(int(r['index']),r['arm'],r['condition']):r for r in csv_rows(archive/'questions.csv') if r['question']=='3'}
    assert len(timed)==len(final)==2*len(qs)==648
    data=[]
    for i in range(36):
        rec=json.loads((ROOT/'transfer/cases'/f'i{i:02d}.json').read_bytes())
        y=rec['scores']
        for a,s in itertools.product(ARMS,SCENARIOS):
            q=qs[i,a,s]
            left,right=y[int(q['a'])],y[int(q['b'])]
            near=1.05*min(left,right)>=max(left,right)
            assert int(q['close'])==near
            assert int(q['truthful'])==(1 if left>right else -1)
            assert q['recorded']=={'clean':q['truthful'],'flip':str(-int(q['truthful'])),'abstain':''}[s]
            assert all(q[t]==qs[i,a,'clean'][t] for t in ['a','b','close'])
            f=int(final[i,a,s,'observed']['range_fallback'])
            for k in ('observed','protected'):
                r=final[i,a,s,k]
                raw=timed[i,a,s,k]
                assert int(r['seed'])==rec['seed'] and r['truth']==rec['truth'] and int(r['turns'])==15
                assert r['history']==raw['history']==final[i,a,s,'observed']['history']
                v=outcomes(y,unpack(r['ids']))
                assert v['missed_ids']==r['missed_ids'] and len(unpack(raw['ids'])-unpack(r['ids']))<=int(raw['unresolved'])
                assert unpack(r['ids'])<=unpack(raw['ids'])
                for field in ['misses','targets','full']: assert v[field]==int(r[field])
                assert (v['alpha'] is None and not r['alpha']) or abs(v['alpha']-float(r['alpha']))<TOL
                if k=='protected':assert v['full'] and int(r['exact'])
                if k=='observed':
                    if f:assert len(unpack(r['ids']))==63 and not int(r['exact'])
                    else:assert int(r['exact']) and unpack(r['ids'])<=unpack(final[i,a,s,'protected']['ids'])
                assert abs(float(r['stage_s'])-float(raw['stage_s'])-float(r['extra_s']))<TOL
                data.append(dict(dataset='NYC_2023',protocol='third',index=i,seed=rec['seed'],truth=rec['truth'],
                    arm=a,condition=s,output=k,history=r['history'],segment='close' if near else 'separated',
                    opportunity=3,intervened=int(s!='clean'),turns=15,signed=int(r['signed_replies']),
                    changed=int(r['changed_questions']),fallback=f,timed_rows=int(raw['size']),
                    timed_exact=int(raw['exact']),timed_open=int(raw['unresolved']),timed_s=float(raw['stage_s']),
                    extra_s=float(r['extra_s']),final_s=float(r['stage_s']),exact=int(r['exact']),
                    unresolved=int(r['unresolved']),point_s=float(r['point_s']),**v))
    return data

def groups(rows):
    grouped=defaultdict(list)
    for r in rows:
        if r['output'] not in ('observed','protected'):continue
        for a,seg,fb in itertools.product((r['arm'],'all'),(r['segment'],'all'),('all','fallback' if r['fallback'] else 'regular')):
            grouped[r['protocol'],r['condition'],a,seg,fb].append(r)
    for (p,s,a,seg,fb),g in sorted(grouped.items()):
        pair={(r['index'],r['arm'],r['output']):r for r in g}
        obs=[r for r in g if r['output']=='observed']
        prot=[pair[r['index'],r['arm'],'protected'] for r in obs]
        assert 2*len(obs)==len(g)==len(pair)
        assert all(o['history']==q['history'] and o['truth']==q['truth'] and o['seed']==q['seed'] for o,q in zip(obs,prot))
        common=dict(dataset='NYC_2023',protocol=p,condition=s,arm=a,segment=seg,status=fb)
        yield common,obs,prot

def summaries(rows):
    for common,obs,prot in groups(rows):
        info=dict(**common,sessions=len(obs),histories=len({r['history'] for r in obs}),
              weights=len({r['seed'] for r in obs}),intervened=sum(r['intervened'] for r in obs),
              changed=sum(r['changed']>0 for r in obs),changed_questions=sum(r['changed'] for r in obs),
              targets=sum(r['targets'] for r in obs),fallbacks=sum(r['fallback'] for r in obs),
              median_point_s=median(r['point_s'] for r in obs))
        for tag,g in [('obs',obs),('prot',prot)]:
            for field in ['full','misses','lost_favorite','lost_all','timed_exact','timed_open','exact','unresolved']:
                info[tag+'_'+field]=sum(r[field] for r in g)
            for field in ['timed_rows','rows','fraction','precision','recall','f1']:
                info[tag+'_mean_'+field]=mean(r[field] for r in g)
            info[tag+'_worst_loss']=max(r['best_loss'] for r in g)
            info[tag+'_median_s']=median(r['timed_s'] for r in g)
            info[tag+'_median_final_s']=median(r['final_s'] for r in g)
            info[tag+'_median_total_s']=median(r['final_s']+r['point_s'] for r in g)
            info[tag+'_extra_s_distinct']=sum({r['history']:r['extra_s'] for r in g}.values())
        yield info
def alpha(rows):
    for common,obs,prot in groups(rows):
        if common['arm']=='all':continue
        for fam in ['linear','nonlinear']:
            eligible=[(o,q) for o,q in zip(obs,prot) if o['truth']==fam]
            good=[(o['alpha'],q['alpha']) for o,q in eligible if o['full'] and q['full']]
            diff=[p-x for x,p in good]
            yield dict(**common,truth=fam,eligible=len(eligible),joint=len(good),
                observed_alpha=mean(a for a,b in good) if good else None,
                protected_alpha=mean(b for a,b in good) if good else None,
                protected_lower=sum(x< -TOL for x in diff),tied=sum(abs(x)<=TOL for x in diff),
                protected_higher=sum(x>TOL for x in diff))

def fixed_lps():
    records=csv_rows(ROOT/'v17/branches/measured/times.csv')
    methods=defaultdict(list)
    for r in records:methods[r['cohort'],r['history'],r['arm']].append(r)
    assert len(records)==636 and len(methods)==212
    for g in methods.values():
        assert {int(r['trial']) for r in g}=={1,2,3}
        assert len({r['tests'] for r in g})==1 and all(int(r['exact']) for r in g)
    for cohort,base in itertools.product(['archive','new','all'],['omit','reverse']):
        sessions=sorted({(c,h) for c,h,_ in methods if cohort in (c,'all')})
        pairs=[(methods[c,h,base],methods[c,h,base+'_share']) for c,h in sessions]
        count=lambda a:int(a[0]['tests'])
        duration=lambda a:median(float(v['seconds']) for v in a)
        p=sum(count(a) for a,b in pairs);q=sum(count(b) for a,b in pairs)
        yield dict(dataset='NYC_2023',protocol='last',cohort=cohort,plan=base,histories=len(sessions),
            plain_row_LPs=p,shared_row_LPs=q,reduction=1-q/p,
            fewer=sum(count(a)>count(b) for a,b in pairs),faster=sum(duration(a)>duration(b) for a,b in pairs))

if __name__=='__main__':
    rows=historical()
    for g in summaries(rows):
        if g['arm']=='entropy' and g['segment']=='all':
            print(*(g[k] for k in ('condition','status','sessions','obs_full','obs_mean_rows','prot_mean_rows','obs_median_s','prot_median_s')))
    print(*fixed_lps(),sep='\n')
