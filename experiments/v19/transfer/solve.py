"""One-error, four-attribute membership with full branch transfer and independent replay.
Single process entry point. Input comparisons are distinct weak winner/loser ID pairs.
"""
from pathlib import Path
import sys,json,os,hashlib,time,math,argparse
if not __debug__:raise RuntimeError('Run with Python assertions enabled')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'v18/scale'))
import run as audit
import measure as m
np=m.np
e=m.e
def validate(data):
    if set(data)!={'X','answers','trusted','interval','epsilon'}:raise ValueError('Expected X, answers, trusted, interval and epsilon')
    rows=data['X']
    if not isinstance(rows,list) or not rows or not all(isinstance(x,list) and len(x)==4 and all(type(a) in (int,float) and 0<=a<=1 for a in x) for x in rows):
        raise ValueError('Nonempty n by 4 benefit matrix required')
    if data['interval']!=[.5,1.5] or data['epsilon']!=.05:raise ValueError('This solver supports [0.5,1.5] and epsilon 0.05 only')
    pairs=data['answers']
    if not isinstance(pairs,list) or not 0<=len(pairs)<=14 or not all(isinstance(x,list) and len(x)==2 and all(type(i) is int and 0<=i<len(rows) for i in x) and x[0]!=x[1] for x in pairs):
        raise ValueError('Expected up to 14 ordered pairs of different row IDs')
    if len({tuple(sorted(p)) for p in pairs})!=len(pairs):raise ValueError('Duplicate unordered comparisons unsupported')
    if type(data['trusted'])!=bool:raise ValueError('Explicit boolean trust flag required')
    return [[float(a) for a in row] for row in rows],[[i,j,1] for i,j in pairs]
def digest(d):
    return hashlib.sha256(json.dumps(d,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def solver(data,arm='omit_share'):
    assert arm in ('omit','omit_share')
    x,h=validate(data)
    if not data['trusted'] or len(h)<2:raise ValueError('Full search requires trusted features and interval and at least two weak replies')
    start=time.perf_counter()
    c=m.g.Catalog(x)
    c.pre=np.ones(len(x),bool)
    c.order=np.argsort(c.X.mean(1),kind='stable')
    cx=m.finish_check.Checker(x,c.sky.tolist())
    lp=m.v.s.linprog
    n=0
    def count(*a,**kw):
        nonlocal n
        n+=1
        return lp(*a,**kw)
    m.v.s.linprog=e.cert.linprog=count
    try:
        t=time.perf_counter()
        opposite=[e.conflict(c,e.flip(h,i)) for i in range(len(h))]
        indices=[i for i,o in enumerate(opposite) if o is None] or [0]
        def reduced(h,arm):
            full=m.ORIGINAL(h,arm)
            return [full[i] for i in indices]
        e.branches=reduced
        r=e.measure(c,cx,h,arm)
        seconds=time.perf_counter()-t
    finally:
        m.v.s.linprog=e.cert.linprog=lp
        e.branches=m.ORIGINAL
    r.update(input_sha=digest(data),opposite=opposite,indices=indices,all_lp=n,search_s=seconds,
             prep_s=t-start,cover=c.sky.tolist(),environment=m.environment())
    return r
def replay(data,r):
    x,h=validate(data)
    assert data['trusted'] and len(h)>=2 and digest(data)==r['input_sha']
    assert r['arm'] in ('omit','omit_share') and len(r['opposite'])==len(h)
    for i,proof in enumerate(r['opposite']):
        if proof is not None:audit.audit17.check_conflict(x,e.flip(h,i),proof)
    live=[i for i,o in enumerate(r['opposite']) if o is None] or [0]
    assert live==r['indices'] and len(r['conflict'])==len(live)
    bs=[m.ORIGINAL(h,r['arm'])[i] for i in live]
    prior=set(range(len(x)))
    m.v.check.ROWS=range(len(x))
    if all(a is not None for a in r['conflict']):
        for branch,proof in zip(bs,r['conflict']):audit.audit17.check_conflict(x,branch,proof)
        return dict(status='conflict_fallback',retained=sorted(prior),witnessed=[],unresolved=sorted(prior))
    cx=m.finish_check.Checker(x,r['cover'])
    dies,birth=audit.replay(x,prior,m.v.bounds(x),cx,bs,r)
    last=len(r['ops'])
    kept=np.flatnonzero(dies>last).tolist()
    wit=np.flatnonzero(birth<=last).tolist()
    assert kept==r['outer'] and wit==r['seen'] and set(wit)<=set(kept)
    return dict(status='exact' if kept==wit else 'outer',retained=kept,witnessed=wit,unresolved=sorted(set(kept)-set(wit)))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--separate',action='store_true')
    opt=p.add_mutually_exclusive_group()
    opt.add_argument('--write-proof',type=Path)
    opt.add_argument('--replay',type=Path)
    a=p.parse_args()
    data=json.loads(a.input.read_bytes())
    x,h=validate(data)
    if not data['trusted'] or len(h)<2:
        if a.replay or a.write_proof:p.error('No proof requested for a conservative fallback')
        out=dict(status='untrusted' if not data['trusted'] else 'insufficient_comparisons',retained=list(range(len(x))),witnessed=[],unresolved=list(range(len(x))))
    else:
        if a.write_proof and a.write_proof.exists():p.error('Choose a new proof path')
        r=m.v.check.load(a.replay) if a.replay else solver(data,'omit' if a.separate else 'omit_share')
        r=json.loads(json.dumps(r))
        out=replay(data,r)
        if a.write_proof:m.v.s.write(a.write_proof,r)
        out.update(plan=r['arm'],row_lp=r['tests'],all_lp=r['all_lp'],branches=len(r['indices']),viable=sum(z is None for z in r['conflict']))
    print(json.dumps(dict(turns=1+len(h),**out)))
if __name__=='__main__':main()
