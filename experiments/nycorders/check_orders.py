"""Validate proofs, recorded comparisons and arithmetic without optimizing."""
from run import BASE,NYC,arms,histories,summarize,fingerprint,digest,load,np,csv_save
from check import ROWS,range_mask,check_cut,masses,floor_power,witness,read_csv
from finish_check import pairs,Checker,inputs
from statistics import median,mean
from pathlib import Path
import json,csv,argparse

def report(path,values,write):
    if write:
        csv_save(path,values)
    assert read_csv(path)==[{k:str(v) for k,v in row.items()} for row in values],path

def development():
    d=BASE/'development'/'run'
    e=load(d/'environment.json')
    for p,sha in e['files'].items():
        assert fingerprint(NYC/p)==sha
    trials=read_csv(d/'trials.csv')
    table=read_csv(d/'checked.csv')
    assert len(trials)==15 and len(table)==5
    for row in table:
        obs=[r for r in trials if (r['arm'],r['mean_order'])==(row['arm'],row['mean_order'])]
        assert len(obs)==3 and len({r['proof_hash'] for r in obs})==1
        assert all(r['kept']==r['witnessed']==row['kept']==row['witnessed']=='690' for r in obs)
        assert row['exact_ids']=='True'
        assert all(r['tests']==row['tests'] for r in obs)
        assert median(float(r['seconds']) for r in obs)==float(row['median_seconds'])
        assert sum(int(row[c]) for c in ['kept','at_pivot','other_below_or_equal','other_above','other_incomparable'])==5426
    print('Development records agree with their five reported summaries.')

def check(folder,write=False):
    development()
    env=load(folder/'environment.json')
    assert env['program']==fingerprint(BASE/'run.py')
    for p,sha in env['files'].items():assert fingerprint(NYC/p)==sha
    tags=histories()[:1] if env['smoke'] else histories()
    assert tags==env['tags']
    X,h=inputs()
    U=np.asarray(X)
    rank=np.argsort(U.mean(axis=1),kind='stable')[::-1].argsort()
    V=[[tuple(floor_power(z,k,32) for k in (1,2,3)) for z in x] for x in X]
    prior=sorted(range_mask(load(NYC/'results/range.json.gz'),V,max(ROWS,key=lambda i:min(X[i]))))
    old=load(NYC/'finish/proofs.json.gz')
    checker=Checker(X,old['cover'])
    assert old['sets']['73141-linear']==old['sets']['73141-nonlinear']
    rows=read_csv(folder/'trials.csv')
    assert len(rows)==2*len(tags)*env['reps']
    summ=summarize(rows,tags,env['reps'])
    report(folder/'summary.csv',summ,False)
    audits=[]
    results={}
    for cpu in env['cpus']:
        meta=load(folder/f'preparation-{cpu}.json')
        assert meta['range_rows']==len(prior) and meta['cpu']==cpu
        assert all(meta[k]>0 for k in ('range_s','cover_s','build_s'))
    for i,tag in enumerate(tags):
        choices=pairs(h[tag])
        assert len({tuple(sorted(pair)) for pair in choices})==len(choices)==14
        assert len({r['cpu'] for r in rows if r['history']==tag})==1
        for method in ('dominance','ceiling'):
            obs=[r for r in rows if r['history']==tag and r['arm']==method]
            assert sorted(int(r['rep']) for r in obs)==list(range(1,env['reps']+1))
            obj=load(folder/f'{tag}_{method}.json.gz')
            sig=digest(obj)
            for rec in obs:
                assert rec['proof']==sig
                assert arms(i,int(rec['rep'])-1)[int(rec['position'])-1]==method
                assert int(rec['cpu']) in env['cpus']
                assert float(rec['seconds'])>0
                assert abs(sum(float(rec[k]) for k in ('base_s','convert_s','completion_s'))-float(rec['seconds']))<1e-10
            live=np.array(prior)
            seen=set()
            # Between accepted events all unsuccessful attempts leave the state
            # unchanged. A rank reset marks the second pass. Where no reset
            # occurs, test the all-first-pass interpretation for consistency.
            attempts=0
            stage=1
            last=-1
            accepted=dominated=incomparable=above=profiles=0
            for kind,x,*payload in obj['objects']:
                assert x in live and x not in seen
                if rank[x]<=last:
                    assert stage==1
                    attempts+=sum(int(idx not in seen) for idx in live[rank[live]>last])
                    last=-1
                    stage=2
                interval=live[(rank[live]>last)&(rank[live]<=rank[x])]
                attempts+=sum(int(idx not in seen) for idx in interval)
                last=rank[x]
                if kind=='witness':
                    add=witness(payload[0],V,h[tag])
                    assert x in add
                    seen.update(add)
                    profiles+=1
                    continue
                assert kind=='exclude'
                cut,alloc,lam=payload
                bound=check_cut(X,h[tag],cut,masses(alloc),lam)
                assert all(a<=b for a,b in zip(X[x],bound))
                if method=='dominance':assert cut==[x]*4
                mask=np.all(U[live]<=bound,axis=1)
                assert x in live[mask]
                others=U[live[mask&(live!=x)]]
                d=np.all(others<=U[x],axis=1)
                a=np.all(others>=U[x],axis=1)&~d
                dominated+=int(d.sum())
                above+=int(a.sum())
                incomparable+=int((~(a|d)).sum())
                live=live[~mask]
                accepted+=1
            assert list(live)==obj['kept'] and sorted(seen)==obj['witnessed']
            kept=set(live.tolist())
            assert seen<=kept
            assert len(prior)==accepted+dominated+incomparable+above+len(kept)
            if method=='dominance':assert above==incomparable==0
            before=len(kept-seen)
            attempts+=sum(int(idx not in seen) for idx in live[rank[live]>last])
            if stage==1:attempts+=before
            w=e=0
            for kind,x,*payload in obj['finish']:
                assert x in kept-seen
                if kind=='w':
                    checker.witness(x,choices,*payload)
                    seen.add(x)
                    w+=1
                else:
                    assert kind=='e'
                    checker.exclude(x,choices,payload[0])
                    kept.remove(x)
                    e+=1
            assert sorted(kept)==obj['end'] and sorted(seen)==obj['end_witnessed']
            oracle=set(old['sets'][tag]['kept'])
            assert seen<=oracle<=kept
            vals=dict(initial_open=before,new_w=w,new_e=e,unresolved=len(kept-seen),size=len(kept),profiles=profiles,successful=accepted)
            for rec in obs:
                assert all(int(rec[k])==v for k,v in vals.items())
                assert int(rec['tests'])==attempts,(tag,method,attempts,rec['tests'])
            audits.append(dict(history=tag,arm=method,reference_count=len(oracle),exact=int(oracle==kept==seen),
                attempts=attempts,tested_exclusions=accepted,other_dominated_or_equal=dominated,other_above=above,other_incomparable=incomparable,
                finished_exclusions=e,retained=len(kept),witnessed=len(seen),unresolved=len(kept-seen)))
            results[tag,method]=kept
        print(tag,'dominance and ceiling kept',len(results[tag,'dominance']),len(results[tag,'ceiling']),'median ratio',round(summ[i]['ratio'],3),flush=True)
    report(folder/'proof_audit.csv',audits,write)
    # Two evaluation profiles have the same transcript. They each get a score, but timing uses one execution.
    ev=load(NYC/'evaluation.json','af50237bb0161a84ab95d19f16db1baccef1d3dff29ce0997834f628cc2640c8')
    score=[]
    for cid,cc in sorted(ev.items()):
        tag=cc['history']
        if tag=='73141-nonlinear':tag='73141-linear'
        if tag not in tags:continue
        family=cc['history'].split('-')[-1]
        u=U**cc['powers']@np.array(cc['weights'])
        diff=u.max()-1.05*u
        T=set(np.flatnonzero(diff<=1e-12))
        assert T==set(cc['targets'])
        joint=all(T<=results[tag,m] for m in ('dominance','ceiling'))
        assert joint, 'A prerequisite failed. Do not quote slack.'
        for method in ('dominance','ceiling'):
            kept=results[tag,method]
            num=len(kept&T)
            score.append(dict(case=cid,history=tag,family=family,arm=method,targets=len(T),kept=len(kept),
                              fraction=len(kept)/len(X),precision=num/len(kept),recall=num/len(T),misses=len(T)-num,
                              joint=int(joint),alpha=max(0.,float(diff[sorted(kept-T)].max())) if kept-T else 0.))
    report(folder/'quality.csv',score,write)
    paired=[]
    for family in ('linear','nonlinear'):
        sub=[z for z in score if z['family']==family]
        if not sub:continue
        lhs={z['case']:z['alpha'] for z in sub if z['arm']=='ceiling' and z['joint']}
        rhs={z['case']:z['alpha'] for z in sub if z['arm']=='dominance' and z['joint']}
        assert lhs.keys()==rhs.keys()
        delta=[lhs[t]-rhs[t] for t in lhs]
        paired.append(dict(dataset='NYC2024',family=family,eligible=len(sub)//2,joint=len(delta),
                           ceiling=mean(lhs.values()),dominance=mean(rhs.values()),
                           lower=sum(d<-1e-12 for d in delta),tie=sum(abs(d)<=1e-12 for d in delta),higher=sum(d>1e-12 for d in delta)))
    report(folder/'paired_alpha.csv',paired,write)
    print('Proofs verified. Exact configurations',sum(o['exact'] for o in audits),'of',len(audits))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path,nargs='?',default=BASE/'measured')
    ap.add_argument('--write',action='store_true',help='Generate post-hoc tables after a fresh execution.')
    a=ap.parse_args()
    check(a.folder,a.write)
