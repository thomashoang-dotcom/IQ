"""Replay final-answer reversals using checked power refinement."""
from engine import *
import argparse,csv,statistics,tempfile
from collections import defaultdict
def make(d,save):
    x,rows,assign=inputs()
    env=read(d/'identity.json')
    assert env['code']==sha(HERE/'engine.py') and env['search']==sha(EXP/'cert23/verify23.py') and env['inputs']==sha(HERE.parent/'robust/measured/profiles.json')
    b=v.bounds(x)
    checker=v.Checker(x,v.finish.cover(np.array(x)))
    rec=v.check.load(EXP/'cert23/measured/range.gz')['proofs']
    prior=v.check.range_mask(rec,b,int(np.array(x).min(1).argmax()))
    jobs={key(h):h for hs in assign.values() for h in hs}
    records={};branches=[]
    for u,h in jobs.items():
        obj=json.loads(gzip.decompress((d/'proofs'/(u+'.gz')).read_bytes()))
        live,witnessed,_,_=v.audit(x,b,checker,prior,h,'ceiling_low',obj)
        assert witnessed<=live<=prior and obj['online']>0
        records[u]=live,witnessed,obj['online']
        branches.append(dict(branch=u,seconds=obj['online'],tests=obj['tests'],rows=len(live),witnessed=len(witnessed),unresolved=len(live-witnessed)))
    summaries=[];cases=[];groups=defaultdict(list);alpha=[]
    for r in rows:
        B=assign[r['id']]
        branch=[records[key(h)] for h in B]
        S=set.union(*(p[0] for p in branch))
        W=set.union(*(p[1] for p in branch))
        y=np.array(r['scores'])
        T=set(np.flatnonzero(1.05*y>=y.max()-1e-12).tolist())
        assert T<=branch[-1][0]<=S and W<=S
        cohort='new' if 'w' in r else 'archive'
        for method,(live,seen,sec) in zip(['clean','last','union'],[branch[-1],branch[0],(S,W,sum(p[2] for p in branch))]):
            a=dict(cohort=cohort,history=key(B[0]),session=r['id'],seed=r['seed'],truth=r['truth'],method=method,turns=15,
                 retained=len(live),verified=len(seen),unresolved=len(live-seen),exact=int(seen==live),
                 targets=len(T),misses=len(T-live),missing=' '.join(map(str,sorted(T-live))),full=int(T<=live),
                 precision=len(T&live)/max(1,len(live)),recall=len(T&live)/len(T),favorite=int(int(y.argmax()) in live),
                 alpha=max([0.]+[float(y.max()-1.05*y[i]) for i in live-T]) if T<=live else '',sum_branch_s=sec)
            groups[cohort,method].append(a);cases.append(a)
    mean=statistics.mean
    for (cohort,m),g in groups.items():
        unique={r['history']:r for r in g}
        summaries.append(dict(cohort=cohort,method=m,sessions=len(g),histories=len(unique),mean_rows=mean(i['retained'] for i in g),
                  fully_covered=sum(i['full'] for i in g),misses=sum(i['misses'] for i in g),
                  favorites=sum(i['favorite'] for i in g),complete_decisions=sum(i['exact'] for i in g),
                  mean_precision=mean(i['precision'] for i in g),mean_recall=mean(i['recall'] for i in g),
                  median_sum_branch_s=statistics.median(i['sum_branch_s'] for i in unique.values())))
        if m=='union':
            for comparator in ('clean','last'):
                for family in ('linear','nonlinear'):
                    A=[i for i in g if i['truth']==family]
                    B={i['session']:i for i in groups[cohort,comparator]}
                    good=[(i['alpha'],B[i['session']]['alpha']) for i in A if B[i['session']]['full'] and i['full']]
                    delta=[a-b for a,b in good]
                    alpha.append(dict(catalog='NYC2023',cohort=cohort,truth=family,left=m,right=comparator,eligible=len(A),joint=len(good),
                            lower=sum(i<-1e-12 for i in delta),tied=sum(abs(i)<=1e-12 for i in delta),higher=sum(i>1e-12 for i in delta),
                            left_mean=mean(a for a,b in good) if good else '',right_mean=mean(b for a,b in good) if good else ''))
    for name,lst in [('cases',cases),('branches',branches),('summary',summaries),('paired_alpha',alpha)]:
        file=d/(name+'.csv')
        if save:
            with file.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(lst[0]));w.writeheader();w.writerows(lst)
        else:assert list(csv.DictReader(file.open()))==[{k:str(v) for k,v in i.items()} for i in lst],file.name
    print(len(records),'distinct branches checked',flush=True)
    print((d/'summary.csv').read_text())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--verify',action='store_true');g.add_argument('--run',action='store_true')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    if a.run:
        if not a.out:parser.error('Choose a separate output folder.')
        fresh(a.out,a.workers)
    make(a.out or HERE/'measured',a.run)
