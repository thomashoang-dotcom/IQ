"""All 120 permutations of the referee's 10-row matrix, same row IDs."""
import itertools,sys
from pathlib import Path
from collect19 import ARMS, np, apply, save, read


def fixture():
    E=np.eye(5)
    X=np.vstack([E,E[1]/8,E[2:]/4,np.ones(5)])
    h=[(1,0,'weak')]+[(i,1,'weak') for i in (2,3,4)]+[(5,i,'weak') for i in (6,7,8)]
    p=np.array([.5,.5,1.5,1.5,1.5])
    weights=np.array([1.,2.,3.,3.,3.])/12
    scores=(X**p)@weights
    assert all(scores[a]>scores[b] for a,b,_ in h)
    assert list(np.flatnonzero(1.05*scores>=scores.max()))==[9]
    return X,h


def permutations(out,write):
    path=out/'columns.json.gz'
    store=[] if write else read(path)
    X,h=fixture()
    reference=None
    checks=[]
    for i,cols in enumerate(itertools.permutations(range(5))):
        data=X[:,cols].copy()
        logs={}
        for arm in ARMS:
            mask,z=apply(arm,data,h,None if write else store[i][arm])
            assert z['turns']==8 and mask[9]
            ids=z['retained']
            assert ids in [[9],[0,1,2,3,4,9]]
            if arm=='v19':
                assert ids==[9]
                if reference is None:reference=z['canonical']
                assert z['canonical']==reference
            logs[arm]=z
            checks.append(dict(method=arm,order=' '.join(map(str,cols)),retained=len(ids),
                               ids=' '.join(map(str,ids)),misses=int(not mask[9]),
                               status=z['status'],reason=z['reason'],turns=z['turns']))
        if write:store.append(logs)
        else:assert store[i]==logs
    assert len(store)==120
    if write:save(path,store)
    summary=[]
    for arm in ARMS:
        group=[r for r in checks if r['method']==arm]
        summary.append(dict(method=arm,orders=len(group),one=sum(r['retained']==1 for r in group),
            six=sum(r['retained']==6 for r in group),misses=sum(r['misses'] for r in group)))
    print('Column orders',summary,flush=True)
    return checks,summary


if __name__=='__main__':
    permutations(Path(sys.argv[1]),True)
