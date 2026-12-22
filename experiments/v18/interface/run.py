"""Replay or measure the IQ public interface study. Use Python -B."""
from pathlib import Path
import argparse
from protected_iq import protect_catalog
from protection_checks import exercise
from statistics import mean, median
from unittest.mock import patch
from collect import (ROOT, HOME, ADAPT, CAT, ARMS, np, old, v, apply, sessions,
                     measure, digests, rows, read, csv, json, hashlib, defaultdict)
from public_iq import filter_catalog, square_bound, check_profile


def reject(f):
    try:
        f()
    except (ValueError, AssertionError):
        return
    raise AssertionError('unexpected acceptance')


def regress():
    X=np.asarray([[1.,0.],[0.,1.],[.25,0.],[0.,9/64],[1.,1.]])
    H=[(0,1,'weak'),(3,2,'weak')]
    def call(h, x=X, **opts):
        result,record=filter_catalog(x,h,trusted=True,**opts)
        r=json.loads(json.dumps(record))
        assert np.array_equal(result,filter_catalog(x,h,r,trusted=True,**opts)[0])
        return np.flatnonzero(result).tolist(),record
    before=[[0,1,4],[0,4],[0,1,4]]
    after=[[0,1,4],[0,4],[4]]
    for i in range(3):
        assert np.flatnonzero(old.filter_catalog(X,H[:i])[0]).tolist()==before[i]
        assert call(H[:i])[0]==after[i]
    proof=call(H)[1]
    assert proof['reason']=='nonlinear'
    assert call([(0,1,'strict'),(3,2,'strict')])[0]==[4]
    reject(lambda:filter_catalog(X,H[::-1],proof,trusted=True))
    reject(lambda:filter_catalog(X,H,proof,trusted=True,hypothetical=True))
    reject(lambda:filter_catalog(X,H,proof,trusted=True,interval=(.5,1.)))
    reject(lambda:filter_catalog(X[::-1],H,proof,trusted=True))
    reject(lambda:filter_catalog(X,H,proof))
    reject(lambda:filter_catalog(X,[(0,1,'weak')]*15,trusted=True))
    reject(lambda:filter_catalog(X,[(0.0,1,'weak')],trusted=True))
    reject(lambda:filter_catalog(X,[(0,1,'')],trusted=True))
    reject(lambda:filter_catalog(X,[(0,0,'tie')],trusted=True))
    proof['consistency'][2][1]=[0,0]
    reject(lambda:filter_catalog(X,H,proof,trusted=True))
    for k in (1,2,3):
        for x in (0.,1.,.1,np.nextafter(.5,1.),np.nextafter(0.,1.)):
            lo,hi=square_bound(x,k)
            a,b=float(x).as_integer_ratio()
            assert hi-lo in (0,1) and lo*lo*b**k<=a**k*(1<<192)<=hi*hi*b**k
    assert call([(0,1,'tie')])[1]['status']=='compatible'
    assert call([(0,1,'abstain'),(1,2,'near')])[1]['turns']==3
    assert call([(0,1,'abstain'),(1,2,'near')])[0]==after[0]
    assert call([(0,1,'weak')],interval=(.5,.75))[1]['reason']=='nonlinear'
    assert call([(0,1,'weak')],interval=(.625,.9))[1]['status']=='undecided'
    assert call(H,interval=(1.,1.5))[1]['status']=='compatible'
    assert call(H,interval=(1.1,1.5))[1]['status']=='undecided'
    assert filter_catalog(X,H)[0].all()
    for box in [None,(-1,1),(1,1),(1,0),(float('nan'),1),(1,float('inf')),(.2,.5),(1.5,2.),(.5,),('x',1)]:
        ids,r=call(H,interval=box)
        assert ids==list(range(5)) and r['status']=='untrusted'
    A=np.array([[1.,0.],[0.,1.],[.5,.5],[.75,.75]])
    cycle=[(0,1,'strict'),(1,2,'weak'),(2,0,'weak')]
    for h,x,why in [(cycle,A,'strict-cycle'), ([(2,3,'strict')],A,'monotonicity'),
                    ([(0,1,'weak'),(0,2,'weak')],np.array([[.01,.01],[1.,0.],[0.,1.]]),'dual')]:
        ids,r=call(h,x)
        assert ids==call([],x)[0] and r['reason']==why
        assert call(h,x,hypothetical=True)[0]==[]
        assert filter_catalog(x,h,hypothetical=True,trusted=False)[0].all()
    assert call(cycle,A)[0]==[0,1,3]
    assert call([(0,1,'weak')],np.zeros((3,2)))[0]==[0,1,2]
    # Withheld proposals must leave uncertain rows in place in both modes.
    with patch.object(v,'lp',side_effect=RuntimeError('forced failure')):
        for hypothetical in [True,False]:
            ids,r=call(H,hypothetical=hypothetical)
            assert set(after[0])<=set(ids) and r['reason']=='feasibility-unresolved'
    with patch.object(v,'verify',side_effect=RuntimeError('forced failure')):
        ids,r=call(H)
        assert ids==after[0] and r['reason']=='exclusion-search-failed'
    for h in ([(0,1,'strict')],[(1,2,'tie')]):
        reject(lambda:protect_catalog(X,h,trusted=True))
    for h in [[],[(0,1,'abstain')],H,[(2,4,'weak'),(3,4,'weak')]]:
        m,ledger=protect_catalog(X,h,trusted=True)
        assert ledger['turns']==len(h)+1
        assert np.array_equal(m,protect_catalog(X,h,ledger,trusted=True)[0])
        assert protect_catalog(X,h)[0].all()
    assert ledger['reason']=='conflict-beyond-budget'
    print('Passed nonlinear, conflict, interval, failure, replay, turn and rounding checks.')


def metrics(S,T,y):
    assert S and T
    missed=sorted(T-S)
    slack='' if missed else max([0.]+[float(y.max()-1.05*y[i]) for i in S-T])
    return dict(size=len(S),fraction=len(S)/len(y),targets=len(T),misses=len(missed),
                full=int(not missed),lost_favorite=int(not S.intersection(np.flatnonzero(y==y.max()))),
                precision=len(T&S)/len(S),recall=len(T&S)/len(T),f1=2*len(T&S)/(len(T)+len(S)),
                alpha=slack,undefined='missed_target' if missed else '',
                missed_ids=' '.join(map(str,missed)),ids=' '.join(map(str,sorted(S))))


def collect_rows(out):
    cfg=read(out/'identity.json')
    assert cfg['files']==digests() and cfg['threads']==cfg['workers']==1 and cfg['trials']==2
    refs={(r['condition'],r['arm'],int(r['index'])):r for r in rows(ADAPT/'secondary_cases.csv')
          if r['output']=='observed'}
    X=np.asarray(read(CAT)['X'])
    src=sessions()
    assert set(refs)==set(src)
    data=[]; times=[]; memo={}
    assert len(list((out/'proofs').glob('*.json.gz')))==len(src)
    for j,(session,h) in enumerate(sorted(src.items())):
        key='-'.join(map(str,session))
        stored=read(out/'proofs'/(key+'.json.gz'))
        assert stored['events']==h
        cond,arm,i=session
        ref=refs[session]
        signed=[[min(a,b),max(a,b),1 if a<b else -1] for a,b,k in h if k=='weak']
        assert hashlib.sha256(json.dumps(signed,separators=(',',':')).encode()).hexdigest()==ref['history']
        assert len(signed)==14-int(cond=='abstain')
        oracle=read(ROOT/'transfer/cases'/('i%02d.json'%i))
        assert int(ref['seed'])==oracle['seed'] and ref['truth']==oracle['truth']
        y=np.array(oracle['scores'])
        T=set(np.flatnonzero(1.05*y>=max(y)-1e-12))
        full=set(map(int,ref['ids'].split()))
        assert bool(int(ref['exact']))!=bool(int(ref['range_fallback']))
        base=dict(dataset='NYC_2023',condition=cond,selector=arm,index=i,seed=ref['seed'],
                  truth=ref['truth'],history=ref['history'],turns=15,signed=len(signed),opening=0)
        timed=stored['measurements']
        assert len(timed)==4
        for pos,item in enumerate(timed):
            r,k=divmod(pos,2)
            assert r==item['rep'] and k==item['position'] and item['ns']>0
            assert item['arm']==ARMS[(j+r+k)%2]
            times.append(dict(**base,**item))
        for m in ARMS:
            saved=stored['plans'][m]
            log=saved['proof']
            # Identical ledgers are checked once per complete byte string.
            code=json.dumps([m,h,log],sort_keys=True)
            if code not in memo:
                mask,r=apply(m,X,h,log)
                assert r==log and log['turns']==15
                memo[code]=np.flatnonzero(mask).tolist()
            assert saved['ids']==memo[code]
            S=set(saved['ids'])
            assert full<=S
            if cond!='flip':
                assert T<=S
            assert (log['status']=='inconsistent')==bool(int(ref['range_fallback']))
            duration=median([t['ns'] for t in timed if t['arm']==m])*1e-9
            data.append(dict(**base,method=m,status=log['status'],action=log['action'],
                             reason=log.get('reason',log['consistency'][1]),
                             fallback=int(log['action']=='range-only'),exact='',seconds=duration,
                             scope='bounded_with_range',**metrics(S,T,y)))
        if data[-2]['status']!='undecided':
            assert data[-2]['ids']==data[-1]['ids']
        fallback=int(ref['range_fallback'])
        data.append(dict(**base,method='full',status='inconsistent' if fallback else 'compatible',
                         action='range-only' if fallback else 'apply',reason='conflict' if fallback else 'witnesses',
                         fallback=fallback,exact=int(ref['exact']),seconds=float(ref['stage_s']),
                         scope='archived_cached_with_followup',**metrics(full,T,y)))
    print('Replayed',len(memo),'distinct public ledgers for',len(src),'sessions.')
    return data,times


def summarize(data):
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
            conflicts=sum(r['status']=='inconsistent' for r in g),fallback=sum(r['fallback'] for r in g),
            targets=sum(r['targets'] for r in g),misses=sum(r['misses'] for r in g),
            full=sum(r['full'] for r in g),lost_favorite=sum(r['lost_favorite'] for r in g),
            **{'mean_'+k:mean(r[k] for r in g) for k in ['size','fraction','precision','recall','f1']},
            scope=g[0]['scope'],median_ms=1000*median(r['seconds'] for r in g))


def pairs(data):
    groups=defaultdict(dict)
    for r in data:
        groups[r['condition'],r['selector'],r['truth']].setdefault(r['index'],{})[r['method']]=r
    for (condition,selector,truth),g in sorted(groups.items()):
        assert len(g)==18
        for l,r in [('v18','v17'),('v18','full')]:
            usable=[(q[l]['alpha'],q[r]['alpha']) for q in g.values() if q[l]['full'] and q[r]['full']]
            dif=[a-b for a,b in usable]
            yield dict(dataset='NYC_2023',condition=condition,selector=selector,truth=truth,left=l,right=r,
                       eligible=len(g),joint=len(dif),lower=sum(t<-1e-12 for t in dif),
                       tied=sum(abs(t)<=1e-12 for t in dif),higher=sum(t>1e-12 for t in dif),
                       alpha_left=mean(a for a,b in usable) if usable else '',
                       alpha_right=mean(b for a,b in usable) if usable else '')


def report(out,write=False):
    data,times=collect_rows(out)
    for name,table in [('cases',data),('trials',times),('summary',list(summarize(data))),
                       ('paired_alpha',list(pairs(data)))]:
        path=out/(name+'.csv')
        if write:
            tmp=path.with_suffix('.partial')
            with tmp.open('w',newline='',encoding='utf8') as stream:
                w=csv.DictWriter(stream,fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)
            tmp.replace(path)
        else:
            assert rows(path)==[{k:str(v) for k,v in r.items()} for r in table],path.name
    for r in summarize(data):
        if r['truth']=='both' and r['selector']=='all':
            print(r['condition'],r['method'],r['full'],r['undecided'],r['conflicts'],
                  round(r['mean_size'],2),round(r['median_ms'],2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--run',action='store_true')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    dest=args.out.resolve() if args.out else HOME/'measured'
    regress()
    if args.run:
        if not args.out or dest.is_relative_to(HOME):
            ap.error('Provide a separate --out directory.')
        measure(dest)
    report(dest,args.run)
    exercise(dest,args.run)
