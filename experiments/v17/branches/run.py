"""Generate or replay all four robust search methods on NYC 2023."""
from search17 import *
from audit17 import replay
from repeat17 import repeat
import csv,argparse,statistics
from statistics import mean,median
COHORTS=('archive','new')
def coded(ids):return ' '.join(map(str,sorted(ids)))
def metrics(y,A,W):
    y=np.array(y)
    T=set(np.flatnonzero(1.05*y>=y.max()-1e-12).tolist())
    assert W<=A and A and T
    delta=max([0.]+[float(y.max()-1.05*y[i]) for i in A-T]) if T<=A else ''
    p=len(T&A)/len(A);r=len(T&A)/len(T)
    return dict(rows=len(A),fraction=len(A)/len(y),witnessed=len(W),unresolved=len(A-W),exact=int(A==W),
                targets=len(T),full=int(T<=A),misses=len(T-A),precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,
                alpha=delta,missing_ids=coded(T-A),ids=coded(A),witness_ids=coded(W))
def save_csv(out,name,rows,write):
    p=out/(name+'.csv')
    if write:
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:
        with p.open(newline='') as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows],p
def logs(out,reps):
    X,R,jobs=inputs()
    assert len(jobs)==53
    meta=read(out/'identity.json')
    for f,h in meta['digests'].items():assert h==sha(ROOT/f)
    bounds=v.bounds(X)
    cx=v.Checker(X,v.finish.cover(np.array(X)))
    prior=v.check.range_mask(v.check.load(ROOT/'cert23/measured/range.gz')['proofs'],bounds,int(np.array(X).min(1).argmax()))
    cohorts={}
    jr=defaultdict(list)
    for r in R:
        k=key(flip(r['history'],13))
        co='new' if 'w' in r else 'archive'
        assert cohorts.setdefault(k,co)==co
        jr[k].append(r)
    conf={};result={};details=[];percase=[]
    for rep in range(reps):
        path=out if not rep else out/('rep%d'%rep)
        if rep:assert (path/'program.sha256').read_text()==sha(HERE/'repeat17.py')
        for j,(k,h) in enumerate(jobs.items()):
            record=v.check.load(path/'proofs'/(k+'.gz'))
            offset=(j+rep)%4
            assert list(record)==ARMS[offset:]+ARMS[:offset]
            for pos,(arm,obj) in enumerate(record.items()):
                assert arm==obj['arm'] and obj['tests']>=0 and obj['boxes']>=0
                bs=branches(h,arm)
                for g,lam in zip(bs,obj['conflict']):
                    assert conf.setdefault(key(g),lam)==lam
                A,W,cuts=replay(X,bounds,cx,prior,bs,obj)
                assert W<=result.setdefault(k,(A,W))[0]
                assert (A,W)==result[k],k
                co=cohorts[k]
                details.append(dict(cohort=co,history=k,trial=rep+1,order=pos+1,arm=arm,
                    branches=len(bs),impossible=sum(t is not None for t in obj['conflict']),tests=obj['tests'],
                    transferred=obj['transferred'],refinements=obj['refinements'],boxes=obj['boxes'],screen_s=obj['screen'],
                    pivot_stage_s=obj['first'],seconds=obj['seconds'],exact=int(A==W),rows=len(A),witnessed=len(W)))
                # The archived execution is not consulted by the solver.
                cuts['finish']=(A,W)
                for r in jr[k]:
                    for t,(a,w) in cuts.items():
                        m=metrics(r['scores'],a,w)
                        assert m['full'] and w<=W<=A<=a
                        percase.append(dict(dataset='NYC2023',cohort=co,history=k,session=r['id'],seed=r['seed'],truth=r['truth'],
                           trial=rep+1,arm=arm,turns=15,limit=t,**m))
        print('Replayed',len(jobs)*len(ARMS),'searches in trial',rep+1,flush=True)
    # Reconcile the new ledgers with the previous masks. Original row proofs are
    # separately rechecked by the v16-refined stage of the verification job.
    orig=ROOT/'v16/refined/measured'
    old={};checks=[];comparison=[];freshsets={}
    for arm in ARMS[:2]:
        keys={key(g) for h in jobs.values() for g in branches(h,arm)}
        for u in sorted(keys):
            impossible=conf[u] is not None
            rec=dict(form=arm,branch=u,impossible=int(impossible),old_rows='',old_open='',old_search_s='')
            if arm=='reverse':
                x=v.check.load(orig/'proofs'/(u+'.gz'))
                A=set(x['kept']);W=set(x['seen'])
                assert W<=A<=prior and (not impossible or not W)
                old[u]=(A,W)
                rec.update(old_rows=len(A),old_open=len(A-W),old_search_s=x['online'])
            checks.append(rec)
        print(arm,len(keys),'distinct branches,',sum(conf[u] is not None for u in keys),'certified impossible',flush=True)
    assert set(old)=={r['branch'] for r in v.check.read_csv(orig/'branches.csv')}
    for r in R:
        h=flip(r['history'],13);k=key(h);co=cohorts[k]
        keys=[key(g) for g in branches(h,'reverse')]
        for label,valid in [('before',keys),('after',[u for u in keys if conf[u] is None])]:
            A=set.union(*(old[u][0] for u in valid));W=set.union(*(old[u][1] for u in valid))
            if label=='after':
                assert W==A==result[k][0]==result[k][1]
            m=metrics(r['scores'],A,W)
            assert m['full']
            comparison.append(dict(dataset='NYC2023',cohort=co,session=r['id'],seed=r['seed'],truth=r['truth'],history=k,
                             stage=label,**m))
    return details,percase,checks,comparison
def timing(details):
    out=[]
    for co in COHORTS:
        for arm in ARMS:
            by=defaultdict(list)
            for r in details:
                if (r['cohort'],r['arm'])==(co,arm):by[r['history']].append(r)
            def summaries(k):return [median(j[k] for j in item) for item in by.values()]
            out.append(dict(cohort=co,arm=arm,histories=len(by),exact=sum(min(i['exact'] for i in item) for item in by.values()),
                       sum_tests=sum(summaries('tests')),sum_transferred=sum(summaries('transferred')),sum_boxes=sum(summaries('boxes')),
                       median_screen_s=median(summaries('screen_s')),median_s=median(summaries('seconds')),sum_s=sum(summaries('seconds'))))
    return out
def paired_time(details):
    records=[]
    for co in COHORTS:
        by=defaultdict(lambda:defaultdict(list))
        for r in details:
            if r['cohort']==co:
                assert r['exact']
                by[r['history']][r['arm']].append(r['seconds'])
        for l,r in [('reverse_share','reverse'),('omit_share','omit'),('omit','reverse'),('omit_share','reverse_share')]:
            contrasts=[(median(i[l]),median(i[r])) for i in by.values()]
            wins=sum(a<b for a,b in contrasts)
            ties=sum(a==b for a,b in contrasts)
            records.append(dict(cohort=co,left=l,right=r,histories=len(contrasts),lower=wins,tied=ties,higher=len(contrasts)-wins-ties,
                         median_left_minus_right_s=median(a-b for a,b in contrasts),
                         median_right_over_left=median(b/a for a,b in contrasts)))
    return records

def quality(percase):
    out=[]
    for co in COHORTS:
        for t in DEADLINES+['finish']:
            for arm in ARMS:
                z=[r for r in percase if (r['cohort'],r['limit'],r['arm'])==(co,t,arm)]
                out.append(dict(cohort=co,limit=t,arm=arm,sessions=len(set(i['session'] for i in z)),trials=len(set(i['trial'] for i in z)),records=len(z),
                       exact=sum(i['exact'] for i in z),misses=sum(i['misses'] for i in z),mean_rows=mean(i['rows'] for i in z),
                       mean_open=mean(i['unresolved'] for i in z),mean_precision=mean(i['precision'] for i in z),mean_recall=mean(i['recall'] for i in z)))
    return out

def alpha(percase,comparison):
    rows=[]
    def compare(pool,l,r,limit,trial,idx):
        for co in COHORTS:
            for family in ['linear','nonlinear']:
                z=[s for s in pool if s['cohort']==co and s['truth']==family]
                a={s['session']:s for s in z if s[idx]==l};b={s['session']:s for s in z if s[idx]==r}
                assert set(a)==set(b) and len(a)==(18 if co=='archive' else 12)
                u=[k for k in a if a[k]['full'] and b[k]['full']]
                d=[a[k]['alpha']-b[k]['alpha'] for k in u]
                rows.append(dict(dataset='NYC2023',cohort=co,truth=family,limit=limit,trial=trial,left=l,right=r,
                           eligible=len(a),joint=len(u),exact_left=sum(i['exact'] for i in a.values()),exact_right=sum(i['exact'] for i in b.values()),
                           mean_rows_left=mean(i['rows'] for i in a.values()),mean_rows_right=mean(i['rows'] for i in b.values()),
                           left_alpha=mean(a[k]['alpha'] for k in u) if u else '',right_alpha=mean(b[k]['alpha'] for k in u) if u else '',
                           lower=sum(v< -1e-12 for v in d),tie=sum(abs(v)<=1e-12 for v in d),higher=sum(v>1e-12 for v in d)))
    compare(comparison,'after','before','old_ledger',0,'stage')
    for t in DEADLINES+['finish']:
        for trial in sorted({r['trial'] for r in percase}):
            z=[i for i in percase if i['limit']==t and i['trial']==trial]
            for l,r in [('reverse_share','reverse'),('omit_share','omit'),('omit','reverse'),('omit_share','reverse_share')]:
                compare(z,l,r,t,trial,'arm')
    return rows

def report(out,write,reps=3):
    details,percase,checks,comparison=logs(out,reps)
    summary=timing(details);prefixes=quality(percase)
    for name,table in [('times',details),('cases',percase),('conflicts',checks),('old_ledger',comparison),
                 ('summary',summary),('paired_time',paired_time(details)),('deadlines',prefixes),('paired_alpha',alpha(percase,comparison))]:
        save_csv(out,name,table,write)
    print((out/'summary.csv').read_text())
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--verify',action='store_true')
    group.add_argument('--run',action='store_true')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--workers',type=int,choices=[1,2,3],default=3)
    arg=parser.parse_args()
    out=arg.out.resolve() if arg.out else HERE/'measured'
    if arg.run:
        if not arg.out or out.is_relative_to(HERE):parser.error('Supply --out with a separate destination')
        fresh(out,arg.workers)
        repeat(out,arg.workers)
    report(out,arg.run)
