"""Small corruption tests. No solver needed."""
from batch import data,Path,load,classify, v,np
from copy import deepcopy
from witnesses import lower
def rejected(fn):
    try:fn()
    except (AssertionError,ValueError,IndexError):return
    raise RuntimeError('Expected rejection')
def run():
    obs,mats=data()
    c=obs[0]
    X=mats[c['matrix']]
    history=c['history']
    d=Path('results')
    records=load(d/('range_'+c['matrix'][:16]+'.gz'))['log']
    R,_,_=classify(X,records)
    prev=deepcopy(records)
    prev[0][1]=[0]*6
    rejected(lambda:classify(X,prev))
    rejected(lambda:classify(X,records[:-1]))
    mixed=next(a for a in load(d/'case_00.gz')['logs'] if a['arm']=='mixed')
    proof=mixed['proofs'][0]
    assert not v.replay(X,R,history,[proof])[proof['pivot']]
    def test(prop):
        rejected(lambda: v.replay(X,R,history,[prop]))
    p=deepcopy(proof)
    p['mixture'][0][1]+=1
    test(p)
    p=deepcopy(proof)
    p['dual'][0]=-1
    test(p)
    p=deepcopy(proof)
    p['limits']=[float(1).hex()]*X.shape[1]
    test(p)
    p=deepcopy(proof)
    p['dual']=[]
    rejected(lambda: v.replay(X,R,[],[p]))
    witnesses=load(d/'witnesses.gz')[c['case_id']]
    witnesses[0][1][0]=2**40
    rejected(lambda:lower(X,history,witnesses))
    # Positive endpoints alone are insufficient. The signed sum
    # (1/4)^p - (1/2)^p + 0.24 is negative at p=1.
    terms={0.25:100*v.M,0.5:-100*v.M,1.:24*v.M}
    assert all(sum(a*(x**p) for x,a in terms.items())>0 for p in (.5,1.5))
    assert not v.positive(terms,100)
    print('Corrupted masses, omission, invalid ceilings, empty answers and interior violation rejected.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    run()
