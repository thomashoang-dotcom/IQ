"""Conservative reference union for at most one wrong weak reply."""
from numbers import Integral
from public_iq import filter_catalog, np, old


def protect_catalog(X,events,record=None,*,trusted=False,interval=(.5,1.5)):
    """Recompute one bounded mask per omission. This wrapper does not share proofs.

    The guarantee requires accurate features and a correct range. Only weak
    binary answers can be wrong here. Abstentions and near responses provide
    no constraints. Replacing a reply by an abstention in an internal branch
    leaves the number and order of comparison turns unchanged.
    """
    h=[]
    for a,b,k in events:
        if (k not in ('weak','near','abstain') or type(k) is not str
            or any(isinstance(i,bool) or not isinstance(i,Integral) for i in (a,b))):
            raise ValueError('Use weak binary choices or abstentions with integer IDs')
        h.append([int(a),int(b),k])
    spec=old.parse(h,len(X))
    ids=[i for i,(_,_,label) in enumerate(h) if label=='weak']
    out=np.zeros(len(X),dtype=bool)
    audit=dict(version=18, events=h,turns=spec['turns'],omissions=ids,branches=[])
    if record is not None and h!=record.get('events'):
        raise ValueError('Changed answers')
    for j,i in enumerate(ids):
        branch=h.copy()
        branch[i]=h[i][:2]+['abstain']
        prior=record['branches'][j] if record is not None else None
        mask,log=filter_catalog(X,branch,prior,trusted=trusted,interval=interval,hypothetical=True)
        out |= mask
        audit['branches'].append(log)
    if not out.any():
        prior=record['base'] if record is not None else None
        out,log=filter_catalog(X,[r[:2]+['abstain'] for r in h],prior,trusted=trusted,interval=interval)
        audit.update(base=log,action='range-only' if log['action']!='keep-all' else 'keep-all',
                     reason='conflict-beyond-budget' if ids else log['reason'])
    else:
        untrusted=audit['branches'][0]['status']=='untrusted'
        audit.update(action='keep-all' if untrusted else 'union',
                     reason=audit['branches'][0]['reason'] if untrusted else 'one-omission')
    audit['retained']=np.flatnonzero(out).tolist()
    if record is not None and audit!=record:
        raise ValueError('Changed replay record')
    return out,audit
