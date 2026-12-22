"""Solve one archived NYC 2023 interview. All decision sets use zero-based IDs."""
import argparse, json, sys, time
from unittest.mock import patch
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("interface_records", Path(__file__).with_name("collect.py"))
records = importlib.util.module_from_spec(spec)
spec.loader.exec_module(records)
ROOT, ADAPT, CAT, sessions, apply, np, read, rows = (records.ROOT, records.ADAPT, records.CAT, records.sessions, records.apply, records.np, records.read, records.rows)

sys.path.insert(0,str(ADAPT.parent))
import inference
from inference import engine
from audit17 import replay
import close


def signed(h):
    return [[min(i,j),max(i,j),1 if i<j else -1] for i,j,kind in h if kind=='weak']


def solve(X,h,policy):
    # The archived full solver consumes the signed comparison transcript.
    # Its weak binary rule is specific to the supplied numerical fixture.
    if policy=='observed':
        bs=[h]
        with patch.object(engine,'branches',lambda g,name:[g]):
            proof=engine.measure(engine.c,engine.cx,h,policy)
    else:
        assert policy=='omit_share'
        bs=[h[:i]+h[i+1:] for i in range(len(h))]
        proof=engine.measure(engine.c,engine.cx,h,policy)
    prior=set(np.flatnonzero(engine.c.pre))
    proof=json.loads(json.dumps(proof))
    S,W,_=replay(X,engine.v.bounds(X),engine.cx,prior,bs,proof)
    fallback=policy=='observed' and proof['conflict'][0] is not None
    if fallback:
        assert not S
        S=prior
    elapsed=proof['seconds']
    extra=0.
    for x in sorted(S-W) if not fallback else []:
        active=close.active_branches(h,proof,policy if policy=='observed' else 'protected',x,X)
        excluded=set()
        for i,branch in active.items():
            rec=close.search(engine.c,engine.cx,x,branch)
            extra+=rec['seconds']
            how,*args=rec['result']
            if how=='e':
                engine.cx.exclude(x,engine.pairlist(branch),*args)
                excluded.add(i)
            elif how=='w':
                engine.cx.witness(x,engine.pairlist(branch),*args)
                W.add(x)
                break
            else:
                assert how=='open'
        if set(active)==excluded:
            S.remove(x)
    assert W<=S
    return dict(ids=sorted(map(int,S)),exact=S==W and not fallback,unresolved=len(S-W),
                fallback=fallback,proof_s=elapsed,followup_s=extra)


def demo(index,policy,condition):
    key=condition,policy,index
    H=sessions()[key]
    x=read(CAT)['X']
    X=np.asarray(x)
    print('One range response, 14 comparison turns. Local NYC 2023 row IDs.')
    print('Condition, selector, index',key)
    archive={r['output']:r for r in rows(ADAPT/'secondary_cases.csv')
             if key==(r['condition'],r['arm'],int(r['index']))}
    def saved(k):
        return list(map(int,archive[k]['ids'].split()))
    print('Archived fitted point IDs',saved('point'))
    for name in ('v17','v18'):
        stamp=time.perf_counter()
        mask,log=apply(name,X,H)
        dt=time.perf_counter()-stamp
        ids=np.flatnonzero(mask).tolist()
        print(name,'bounded filter',log['action'],log['status'],log.get('reason',''),len(ids),
              'rows, including range construction',round(dt,5),'s',ids)
        assert set(saved('observed'))<=set(ids)
    engine.initialize(x)
    assert len(H)==14
    for arm,kind in [('observed','observed'),('omit_share','protected')]:
        obj=solve(x,signed(H),arm)
        print('Full search',kind,'with range cached',json.dumps(obj))
        if obj['exact']:
            assert obj['ids']==saved(kind)
        else:
            assert set(saved(kind))<=set(obj['ids'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=int,choices=range(36),default=3)
    p.add_argument('--selector',choices=['random','reinforce','entropy'],default='entropy')
    p.add_argument('--condition',choices=['clean','flip','abstain'],default='clean')
    q=p.parse_args()
    demo(q.index,q.selector,q.condition)
