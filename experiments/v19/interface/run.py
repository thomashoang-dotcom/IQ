"""Study of the bounded filter. Independent of external downloads."""
import argparse,csv,json,hashlib
from collections import defaultdict
from statistics import median,mean
from pathlib import Path
from collect19 import (HERE,ROOT,CAT,ADAPT,ARMS,measure,read,rows,save,sessions,
                       digests,apply,np)
from permutations19 import permutations
from iq19 import protect_catalog


def metrics(S,T,y):
    assert S and T
    missing=sorted(T-S)
    covered=not missing
    return dict(size=len(S),fraction=len(S)/len(y),targets=len(T),full=int(covered),
                precision=len(S&T)/len(S),recall=len(S&T)/len(T),f1=2*len(S&T)/(len(S)+len(T)),
                misses=len(missing),lost_favorite=int(not S.intersection(np.flatnonzero(y==y.max()))),
                alpha=max([0.0]+[float(y.max()-1.05*y[i]) for i in S-T]) if covered else '',
                undefined='' if covered else 'missed_target',
                missed_ids=' '.join(map(str,missing)),ids=' '.join(map(str,sorted(S))))


def cases(out,write):
    identity=read(out/'identity.json')
    assert identity['files']==digests() and identity['workers']==identity['threads']==1
    assert identity['trials']==2
    X=np.asarray(read(CAT)['X'])
    refs={(r['condition'],r['arm'],int(r['index']),r['output']):r
          for r in rows(ADAPT/'secondary_cases.csv') if r['output'] in ('observed','protected')}
    data=[];times=[];memo={};protected=[]
    guard=out/'one_error.json.gz'
    guard_records=[] if write else read(guard)
    obs=sessions()
    assert len(list(out.glob('proof*.json.gz')))==len(obs)
    for j,(key,h) in enumerate(sorted(obs.items())):
        rec=read(out/('proof%03d.json.gz'%j))
        assert rec['key']==list(key) and set(rec['logs'])==set(ARMS)
        cond,arm,i=key
        full=refs[key+('observed',)]
        signed=[[min(a,b),max(a,b),1 if a<b else -1] for a,b,k in h if k=='weak']
        assert len(signed)==14-int(cond=='abstain')
        assert hashlib.sha256(json.dumps(signed,separators=(',',':')).encode()).hexdigest()==full['history']
        truth=read(ROOT/'transfer/cases'/('i%02d.json'%i))
        assert truth['truth']==full['truth'] and truth['seed']==int(full['seed'])
        y=np.asarray(truth['scores'])
        T=set(np.flatnonzero(1.05*y>=y.max()-1e-12))
        base=dict(dataset='NYC_2023',condition=cond,selector=arm,index=i,seed=full['seed'],
                  truth=full['truth'],history=full['history'],turns=15,signed=len(signed),opening=0)
        assert len(rec['times'])==4
        for k,(rep,rank,m,ns) in enumerate(rec['times']):
            assert (rep,rank)==divmod(k,2) and m==ARMS[(j+rep+rank)%2] and ns>0
            times.append(dict(condition=cond,selector=arm,index=i,method=m,rep=rep,position=rank,ns=ns))
        for m in ARMS:
            log=rec['logs'][m]
            keycode=json.dumps([m,h,log],sort_keys=True,separators=(',',':'))
            if keycode not in memo:
                mask,check=apply(m,X,h,log)
                assert check==log and check['turns']==15
                memo[keycode]=np.flatnonzero(mask).tolist()
            assert memo[keycode]==log['retained']
            S=set(log['retained'])
            assert set(map(int,full['ids'].split()))<=S
            if cond!='flip':assert T<=S
            assert (log['status']=='inconsistent')==bool(int(full['range_fallback']))
            delta=S.symmetric_difference(rec['logs']['v18']['retained'])
            duration=median([ns for _,_,k,ns in rec['times'] if k==m])*1e-9
            data.append(dict(**base,method=m,status=log['status'],reason=log['reason'],action=log['action'],
                             fallback=int(log['action']=='range-only'),changed_ids=int(bool(delta)),
                             symmetric_difference=len(delta),seconds=duration,**metrics(S,T,y)))
        if not T<=S:
            assert cond=='flip'
            ref=refs[key+('protected',)]
            audit=None if write else guard_records[len(protected)]
            mask,ledger=protect_catalog(X,h,audit,trusted=True)
            if write:guard_records.append(ledger)
            U=set(np.flatnonzero(mask))
            assert int(ref['exact']) and T<=set(map(int,ref['ids'].split()))<=U
            assert len(ledger['canonical']['branches'])==14 and ledger['turns']==15
            protected.append(dict(**base,ordinary_misses=len(T-S),**metrics(U,T,y)))
    assert len(protected)==len(guard_records)
    if write:save(guard,guard_records)
    print('Replayed',len(memo),'ledgers from',len(obs),'sessions.')
    print('Bounded protection on ordinary failures',len(protected),'sessions,',
          sum(r['ordinary_misses'] for r in protected),'ordinary misses,',
          sum(r['misses'] for r in protected),'protected misses.')
    return data,times,protected


def summary(data):
    groups=defaultdict(list)
    for r in data:
        for selector in ('all',r['selector']):
            for truth in ('both',r['truth']):
                groups[r['condition'],selector,truth,r['method']].append(r)
    for (condition,selector,truth,method),g in sorted(groups.items()):
        yield dict(dataset='NYC_2023',condition=condition,selector=selector,truth=truth,method=method,
            sessions=len(g),histories=len(set(r['history'] for r in g)),
            compatible=sum(r['status']=='compatible' for r in g),
            nonlinear_verified=sum(r['reason']=='nonlinear' for r in g),
            undecided=sum(r['status']=='undecided' for r in g),
            conflicts=sum(r['status']=='inconsistent' for r in g),
            **{k:sum(r[k] for r in g) for k in ('fallback','changed_ids','targets','misses','full','lost_favorite')},
            **{'mean_'+k:mean(r[k] for r in g) for k in ('size','fraction','precision','recall','f1')},
            median_ms=1000*median(r['seconds'] for r in g))


def paired(data):
    groups=defaultdict(dict)
    for r in data:
        groups[r['condition'],r['selector'],r['truth']].setdefault(r['index'],{})[r['method']]=r
    for (condition,selector,truth),g in sorted(groups.items()):
        assert len(g)==18
        usable=[(q['v19']['alpha'],q['v18']['alpha']) for q in g.values() if all(r['full'] for r in q.values())]
        dif=[a-b for a,b in usable]
        yield dict(dataset='NYC_2023',condition=condition,selector=selector,truth=truth,
                   eligible=len(g),joint=len(dif),v19_lower=sum(t<-1e-12 for t in dif),
                   tied=sum(abs(t)<=1e-12 for t in dif),v19_higher=sum(t>1e-12 for t in dif),
                   alpha_v19=mean(a for a,b in usable) if usable else '',
                   alpha_v18=mean(b for a,b in usable) if usable else '')


def report(out,write):
    data,times,protected=cases(out,write)
    cols,counts=permutations(out,write)
    summaries=list(summary(data))
    for name,table in [('cases',data),('trials',times),('summary',summaries),('paired_alpha',list(paired(data))),
                       ('protected',protected),('columns',cols),('permutations',counts)]:
        p=out/(name+'.csv')
        if write:
            tmp=p.with_suffix('.partial')
            with tmp.open('w',newline='',encoding='utf8') as f:
                w=csv.DictWriter(f,fieldnames=list(table[0]) if table else ['condition','selector','index'])
                w.writeheader()
                w.writerows(table)
            tmp.replace(p)
        else:assert rows(p)==[{k:str(v) for k,v in r.items()} for r in table],name
    for r in summaries:
        if r['truth']=='both' and r['selector']=='all':
            print(r['condition'],r['method'],'full',r['full'],'changed',r['changed_ids'],
                  'mean size',round(r['mean_size'],2),'median ms',round(r['median_ms'],2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--run',action='store_true')
    ap.add_argument('--out',type=Path)
    opt=ap.parse_args()
    out=opt.out.resolve() if opt.out else HERE/'measured'
    if opt.run:
        if not opt.out or out.is_relative_to(HERE):ap.error('Use a separate output directory')
        measure(out)
    report(out,opt.run)
