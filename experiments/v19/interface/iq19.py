"""Bounded IQ for numeric catalogs with fixed row IDs and one common power interval.

Apply a deterministic feature order to both the ordinary and protected v18
checker. The evidence under "canonical" stays in solver order. Each profile
under "profiles" uses the caller's original order.
"""
import hashlib
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'v18/interface'))
import public_iq as ordinary
import protected_iq as protected


def feature_order(X):
    """Canonical order for a fixed row order. Identical columns are interchangeable."""
    if not isinstance(X,np.ndarray) or X.ndim!=2 or not min(X.shape) or X.dtype!=np.float64:
        raise ValueError('Supply a nonempty binary64 benefit matrix')
    # Invalid or untrusted data cannot justify any removal. Original bytes
    # remain bound to the record even when a trust check disables filtering.
    return sorted(range(X.shape[1]),key=lambda j:tuple(X[:,j]))


def original_profile(log, order):
    status,kind,evidence=log.get('consistency',('untrusted','none',None))
    if status!='compatible':
        return None
    if kind=='unit':
        p,w=[2]*len(order),evidence
    elif kind=='nonlinear':
        p,w=evidence
    else:
        raise ValueError('Unknown profile type')
    def restore(v):
        ans=[None]*len(order)
        for i,j in enumerate(order):
            ans[j]=v[i]
        return ans
    return dict(powers_twice=restore(p),weight_masses=restore(w))


def _run(X,events,record,mode,trusted,interval):
    order=feature_order(X)
    identity=dict(version=19, mode=mode, shape=list(X.shape),
                  catalog=hashlib.sha256(X.astype('<f8',copy=False).tobytes()).hexdigest(),
                  canonical_to_input=order)
    if record is not None and (not isinstance(record,dict) or record.get('input')!=identity
                               or not isinstance(record.get('canonical'),dict)):
        raise ValueError('Changed input, mode or missing proof record')
    prior=None if record is None else record['canonical']
    fn=ordinary.filter_catalog if mode=='ordinary' else protected.protect_catalog
    # All row IDs and signed answers retain their original indexing. No
    # feature-specific bounds or prior weights are accepted by these APIs.
    A=np.ascontiguousarray(X[:,order])
    result,ledger=fn(A,events,prior,trusted=trusted,interval=interval)
    if mode=='ordinary':
        profiles=[original_profile(ledger,order)]
        status=ledger['status']
    else:
        profiles=[original_profile(r,order) for r in ledger['branches']]
        status=ledger['action']
    audit=dict(input=identity,turns=ledger['turns'],retained=ledger['retained'],
               reason=ledger['reason'],action=ledger['action'],status=status,
               profiles=profiles,canonical=ledger)
    if record is not None and record!=audit:
        raise ValueError('Changed replay evidence')
    return result,audit


def filter_catalog(X,events,record=None,*,trusted=False,interval=(.5,1.5)):
    """Check ordinary weak, strict, tie, near or abstain events. Return mask and record."""
    return _run(X,events,record,'ordinary',trusted,interval)


def protect_catalog(X,events,record=None,*,trusted=False,interval=(.5,1.5)):
    """Allow one wrong weak binary answer. Each omission has its own bounded search."""
    if interval is not None:
        try:
            interval=tuple(interval)
        except TypeError:
            pass
    return _run(X,events,record,'protected',trusted,interval)
