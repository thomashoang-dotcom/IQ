"""Matched one-error unions with the v17 branch engine on larger catalogs."""
import os,sys,json,platform,resource
from pathlib import Path
from time import perf_counter
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'v17/branches'),str(ROOT/'v17/groups')]
import search17 as e
from search17 import v,np
import finish_check
import bench17 as g
ARMS=('single','omit','omit_share')
LIMITS=(1,5,30)
NYC='73141-linear'
LONDON=('38731-linear','38731-nonlinear','38732-linear','38733-linear')
ORIGINAL=e.branches

def branches(h,arm):
    return [h] if arm=='single' else ORIGINAL(h,arm)

def inputs(city):
    xx,H,dev=g.inputs(city)
    if city=='NYC':
        assert H[NYC]==H['73141-nonlinear'] and len(xx)==17167
    else:
        assert city=='London' and len(xx)==5000
        assert tuple(sorted(set(g.unique(H,dev).values())))==LONDON
    saved=v.check.load(ROOT/'v17/groups/measured'/city/'setup.gz')
    assert saved['features']==g.digest(xx) and saved['histories']==H
    v.check.ROWS=range(len(xx))
    return xx,H,saved

def transcript(h,condition):
    assert len(set(finish_check.pairs(h)))==len({tuple(sorted([a,b])) for a,b,s in h})==14
    return h if condition=='clean' else e.flip(h,13)

def fingerprints():
    files=['v14/nyc/'+n for n in ('search.py','check.py','finish.py','finish_check.py','proof/verify.py','proof/catalog.json','histories.json','evaluation.json')]
    files+=['v17/branches/search17.py','v17/branches/audit17.py','cert23/verify23.py','v14/batch/verifier.py','v18/scale/PLAN.md','v18/scale/measure.py','v17/groups/measured/NYC/setup.gz','v17/groups/measured/London/setup.gz']
    return {**g.metadata(),**{n:e.sha(ROOT/n) for n in files}}

def environment():
    return dict(cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),affinity=sorted(os.sched_getaffinity(0)),software=[sys.version,np.__version__,v.s.scipy.__version__],os=platform.platform(),threads=1)

def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def one(dest,city,tag,condition,arm,rep,pos,cpu):
    os.sched_setaffinity(0,{cpu})
    xx,H,saved=inputs(city)
    h=transcript(H[tag],condition)
    pre=perf_counter()
    c=g.Catalog(xx)
    c.order=np.argsort(c.X.mean(1),kind='stable')
    c.pre=np.zeros(len(xx),bool)
    c.pre[saved['pre']]=True
    assert c.sky.tolist()==saved['rivals']
    cx=finish_check.Checker(xx,c.sky.tolist())
    elapsed=perf_counter()-pre
    lp=v.s.linprog
    assert e.cert.linprog is lp
    completed=[]
    stamps=[]
    def clock():
        t=perf_counter()
        stamps.append([t,peak()])
        return t
    def event(*a,**kw):
        caller=sys._getframe(1).f_code.co_name
        if caller=='simplex':
            caller={'witness':'witness','relax':'box'}[sys._getframe(2).f_code.co_name]
        label={'visit':'row','lp':'conflict','witness':'witness','box':'box'}[caller]
        sol=lp(*a,**kw)
        completed.append([perf_counter()-stamps[0][0],label,peak()])
        return sol
    v.s.linprog=e.cert.linprog=event
    e.branches=branches
    e.now=clock
    try:
        r=e.measure(c,cx,h,arm)
    finally:
        v.s.linprog=e.cert.linprog=lp
        e.branches=ORIGINAL
        e.now=perf_counter
    assert len(stamps)==len(r['ops'])+4
    r.update(city=city,tag=tag,condition=condition,repetition=rep,position=pos,
             setup_seconds=elapsed,rss=[(t-stamps[0][0],k) for t,k in stamps],peak_kib=stamps[-1][1],
             completed=completed,environment=environment(),sources=fingerprints())
    assert sum(z[1]=='row' for z in completed)==r['tests']
    assert sum(z[1]=='box' for z in completed)==r['boxes']
    v.s.write(dest,r)
    print(tag,condition,rep,arm,'seconds',round(r['seconds'],3),'row',r['tests'],'all',len(completed),'outer',len(r['outer']),'seen',len(r['seen']),'boxes',r['boxes'],'peak',r['peak_kib'],flush=True)

def settings():
    return [('NYC',NYC,cond,4) for cond in ('clean','last')]+[('London',tag,'clean',2) for tag in LONDON]

def trials(case):
    city,tag,condition,reps=case
    for rep in range(reps):
        order=ARMS if rep<2 else ('omit','omit_share','single')
        if rep%2:order=order[::-1]
        for pos,arm in enumerate(order):
            name=f'{tag}-{condition}-{arm}-{rep}.gz'
            yield name,(city,tag,condition,arm,rep,pos)

if __name__=='__main__':
    one(Path(sys.argv[1]),*sys.argv[2:6],*map(int,sys.argv[6:]))
