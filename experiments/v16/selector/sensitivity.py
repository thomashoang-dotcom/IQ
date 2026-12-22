"""Profile-sensitivity analysis after the interventions, following v15's transfer study."""
import collections
import numpy as np

def sensitivity(pairs,seeds):
    blocks=collections.defaultdict(dict)
    by=('left','left_cap','right','right_cap','output')
    for p in pairs:
        if p['phase']!='adaptive':continue
        blocks[tuple(p[k] for k in by)][p['seed'],p['truth']]=p
    n=len(seeds)
    ind=np.random.default_rng(523121).integers(0,n,(20000,n))
    result=[]
    for group,lookup in sorted(blocks.items()):
        assert len(lookup)==2*n
        for field in ('size_delta','f1_delta'):
            x=np.array([[lookup[s,t][field] for s in seeds] for t in ('linear','nonlinear')],dtype=float)
            for truth,values in zip(('linear','nonlinear','both'),(x[0],x[1],x.mean(axis=0))):
                lo,hi=np.quantile(values[ind].mean(axis=1),[.025,.975])
                drop=(values.sum()-values)/(n-1)
                row=dict(dataset='NYC_2023',phase='adaptive',truth=truth,**dict(zip(by,group)),
                         metric=field,blocks=n,mean=values.mean(),pct025=lo,pct975=hi,
                         leave_one_min=drop.min(),leave_one_max=drop.max(),
                         block_lower=int((values < -1e-12).sum()),
                         block_tied=int((abs(values)<=1e-12).sum()),
                         block_higher=int((values > 1e-12).sum()))
                result.append(row)
    return result
