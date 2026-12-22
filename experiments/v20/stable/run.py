"""Verify or regenerate storage-order checks for the bounded public API."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from collect20 import (HERE, ROOT, ADAPT, CAT, PAST, MODES, ALL, read, rows,
                       sessions, measure, identity, fixture, layouts, reorder,
                       canonical, _restore, np, previous)
from iq20 import filter_catalog


def table(out, name, data, writing):
    path=out/(name+'.csv')
    if writing:
        tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='',encoding='utf-8') as stream:
            w=csv.DictWriter(stream,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
        tmp.replace(path)
    else:
        assert rows(path)==[{k:str(v) for k,v in row.items()} for row in data], name


def ids(mask, mapping):
    return sorted(int(i) for i in np.asarray(mapping)[mask])


def check(out, writing):
    X, h=fixture()
    X0, h0, rowmap, _=canonical(X,h)
    stored=read(out/'layouts.json.gz')
    assert len(stored)==243
    base=stored[0]
    direct=[]
    for (group,i,x,ev,r),obj in zip(layouts(),stored):
        for m,(record,ns) in obj.items():
            fn=previous if m=='v19' else MODES[m]
            mask,log=fn(x,ev,record,trusted=True)
            kept=ids(mask,r)
            assert 9 in kept and 10 not in kept and ns>0 and log['turns']==8
            if m!='v19':
                assert kept==([9] if m=='ordinary' else [0,2,3,4,9])
                if group!='added':
                    assert log['canonical']==base[m][0]['canonical']
            direct.append(dict(group=group,index=i,mode=m,turns=8,retained=len(kept),
                original_ids=' '.join(map(str,kept)),reason=log['reason'],ns=ns))
    table(out,'layouts',direct,writing)
    counts=[]
    for m in ('v19','ordinary','protected'):
        for group in ('rows','columns','added'):
            g=[r for r in direct if r['mode']==m and r['group']==group]
            if not g: continue
            if group=='columns':
                g+= [r for r in direct if r['mode']==m and r['group']=='rows' and r['index']==0]
            counts.append(dict(mode=m,permuted=group,layouts=len(g),
                one=sum(z['retained']==1 for z in g),five=sum(z['retained']==5 for z in g),
                six=sum(z['retained']==6 for z in g)))
    assert counts[0]['one']==48 and counts[0]['six']==72
    table(out,'permutations',counts,writing)
    crossed=[]
    # For every crossed presentation, check equality of the normalized solver
    # input, then undo both row maps on the independently replayed solver masks.
    masks={m:np.isin(np.arange(len(X)),base[m][0]['canonical']['retained']) for m in MODES}
    for p in ALL:
        r=list(p)+list(range(5,10))
        for c in ALL:
            x,ev=reorder(X,h,r,c)
            A,H,mapping,cols=canonical(x,ev)
            assert np.array_equal(X0,A) and H==h0
            assert [r[k] for k in mapping]==rowmap
            u={m:ids(_restore(v,mapping,x),r) for m,v in masks.items()}
            assert u==dict(ordinary=[9],protected=[0,2,3,4,9])
        crossed.append(dict(first_five=' '.join(map(str,p)),columns=len(ALL),
                            ordinary_ids='9',protected_ids='0 2 3 4 9'))
    table(out,'crossed',crossed,writing)
    print('243 direct layouts per v20 filter. 14,400 crossed layouts give identical solver inputs and mapped answers.',flush=True)


def metrics(S,T,y):
    return dict(size=len(S),fraction=len(S)/len(y),targets=len(T),misses=len(T-S),
                full=int(T<=S),precision=len(T&S)/len(S),recall=len(T&S)/len(T),
                f1=2*len(T&S)/(len(T)+len(S)),
                alpha=max([0.0]+[float(y.max()-1.05*y[i]) for i in S-T]) if T<=S else '',
                undefined='' if T<=S else 'missed_target',
                ids=' '.join(map(str,sorted(S))),missed_ids=' '.join(map(str,sorted(T-S))))


def nyc(out, writing):
    X=np.asarray(read(CAT)['X'])
    ref={(r['condition'],r['arm'],int(r['index']),r['output']):r
         for r in rows(ADAPT/'secondary_cases.csv') if r['output'] in ('observed','protected')}
    old={(r['condition'],r['selector'],int(r['index'])):r for r in rows(PAST) if r['method']=='v19'}
    obs=sorted(sessions().items())
    logs=read(out/'nyc.json.gz')
    guards=read(out/'guards.json.gz')
    assert len(logs)==len(obs)==len(old)==324
    groups=defaultdict(list)
    data=[]
    saved=[]
    for j,((key,h),item) in enumerate(zip(obs,logs)):
        cond,arm,i=key
        truth=read(ROOT/'transfer/cases'/('i%02d.json'%i))
        y=np.asarray(truth['scores'])
        T=set(np.flatnonzero(1.05*y>=y.max()-1e-12))
        known=old[key]
        assert known['seed']==str(truth['seed']) and known['truth']==truth['truth']
        base=dict(dataset='NYC_2023',condition=cond,selector=arm,index=i,truth=known['truth'],
                  history=known['history'],seed=known['seed'],turns=15,opening=0,signed=known['signed'])
        record,ns=item['ordinary']
        mask,log=filter_catalog(X,h,record,trusted=True)
        S=set(np.flatnonzero(mask))
        assert ns>0 and log['turns']==15 and log['status']!='fallback'
        assert set(map(int,ref[key+('observed',)]['ids'].split()))<=S
        assert (log['status']=='inconsistent')==bool(int(ref[key+('observed',)]['range_fallback']))
        assert T<=S or cond=='flip'
        diff=S.symmetric_difference(map(int,known['ids'].split()))
        values=metrics(S,T,y)
        row=dict(**base,status=log['status'],reason=log['reason'],changed_ids=int(bool(diff)),
                 difference=len(diff),ns=ns,**values)
        data.append(row)
        groups[cond,arm,known['truth']].append((known,row))
        rng=np.random.default_rng(20019+j)
        r=rng.permutation(len(X))
        cols=rng.permutation(X.shape[1])
        Y,H=reorder(X,h,r,cols)
        A,E,pos,_=canonical(Y,H)
        assert np.array_equal(A,X[np.ix_(record['rows'],record['columns'])])
        assert E==record['canonical']['input']['events']
        assert r[pos].tolist()==record['rows']
        if not T<=S:
            guard=guards[len(saved)]
            assert guard['ordinary'][0]==record
            mask2,p=MODES['protected'](X,h,guard['protected'][0],trusted=True)
            U=set(np.flatnonzero(mask2))
            stronger=ref[key+('protected',)]
            assert p['turns']==15 and int(stronger['exact']) and T<=set(map(int,stronger['ids'].split()))<=U
            saved.append(dict(**base,ordinary_misses=len(T-S),ns=guard['protected'][1],**metrics(U,T,y)))
    assert len(saved)==len(guards)==7
    table(out,'cases',data,writing)
    table(out,'protected',saved,writing)
    paired=[]
    for (cond,arm,truth),group in sorted(groups.items()):
        joint=[(float(r['alpha']),float(z['alpha'])) for r,z in group if int(r['full']) and z['full']]
        delta=[b-a for a,b in joint]
        paired.append(dict(dataset='NYC_2023',condition=cond,selector=arm,truth=truth,
            eligible=len(group),joint=len(joint),lower=sum(d< -1e-12 for d in delta),
            tied=sum(abs(d)<=1e-12 for d in delta),higher=sum(d>1e-12 for d in delta),
            v19_alpha=statistics.mean(a for a,b in joint) if joint else '',
            v20_alpha=statistics.mean(b for a,b in joint) if joint else ''))
    table(out,'paired_alpha',paired,writing)
    summary=[]
    for cond in ('clean','abstain','flip'):
        group=[g for g in data if g['condition']==cond]
        summary.append(dict(dataset='NYC_2023',condition=cond,sessions=len(group),
            mean_rows=statistics.mean(g['size'] for g in group),
            changed_ids=sum(g['changed_ids'] for g in group),
            covered=sum(g['full'] for g in group),targets=sum(g['targets'] for g in group),
            misses=sum(g['misses'] for g in group)))
    table(out,'summary',summary,writing)
    print('NYC 2023 ordinary filters',summary,flush=True)
    print('Protected wrapper retains all targets on all seven ordinary misses.',flush=True)


def scale(out, writing):
    x=np.array([[1.],[.94]])
    y=x/2+.5
    h=[(0,1,'weak')]
    a=[dict(zero=0,one=100,source='benefit')]
    b=[dict(zero=-100,one=100,source='benefit')]
    data=[]
    for mode,fn in MODES.items():
        _,log=fn(x,h,trusted=True,normalization=a)
        for change,matrix,meta in [('origin',x,b),('bytes',y,a),('both',y,b)]:
            try:
                fn(matrix,h,log,trusted=True,normalization=meta)
            except ValueError:
                pass
            else:
                raise AssertionError('accepted stale replay record')
            data.append(dict(mode=mode,changed=change,stale_replay='rejected'))
    assert (x[0]>x[1]) and (y[0]>y[1]) and 21*x[1]<20*x[0] and 21*y[1]>20*y[0]
    table(out,'normalization',data,writing)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run',action='store_true')
    group.add_argument('--verify',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    dest=args.out.resolve() if args.out else HERE/'measured'
    if args.run:
        if not args.out or dest.is_relative_to(HERE):
            parser.error('Use a separate output directory')
        measure(dest)
    assert read(dest/'identity.json')['sources']==identity()
    check(dest,args.run)
    nyc(dest,args.run)
    scale(dest,args.run)
