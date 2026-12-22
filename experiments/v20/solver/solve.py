"""Public four-feature solver for one potentially wrong weak comparison.

Run one request per process. The numerical branch engine uses process-local
state while a query or replay runs. See README.md for the proof contract.
"""
import argparse
import json
import zlib
# v19 transfer.study imports these symbols from solve for its input generator.
import hashlib, os, time
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import kernel
from kernel import m, e, np, power_bounds, use_enclosures, validate, digest
from tie20 import cycles, unit_uniform, closed_binary, check_binary

ROOT = HERE.parents[1]
PLANS = ('omit','omit_share')
FAILURES = (ArithmeticError, AssertionError, ValueError, RuntimeError, IndexError,
            TypeError, KeyError, np.linalg.LinAlgError)


def fallback(n,status):
    return dict(status=status, retained=list(range(n)), witnessed=[],
                unresolved=list(range(n)))


def policy(data,h):
    if not data['trusted']:
        return 'untrusted'
    if len(h)<2:
        return 'insufficient_comparisons'


def solver(data,arm='omit_share'):
    """Build a candidate ledger. Call replay before serving the result."""
    x,h = validate(data)
    if arm not in PLANS:
        raise ValueError('Unknown comparison plan')
    reason = policy(data,h)
    head = dict(input_sha=digest(data), arm=arm)
    if reason:
        return dict(**head, method=reason, outer=list(range(len(x))), seen=[])
    try:
        pairs = data['answers']
        scc = cycles(pairs)
        is_binary = kernel.binary(x)
        if is_binary or scc:
            # No cycle is imposed on branches omitting one of its edges.
            # Its presence only prompts this additional witness attempt.
            head.update(tests=0, all_lp=0, cycles=scc)
            if unit_uniform(x,pairs):
                ids = list(range(len(x)))
                return dict(**head,method='unit_uniform',outer=ids,seen=ids)
            if is_binary:
                b = closed_binary(x,pairs)
                return dict(**head,method='binary',seen=b['outer'], **b)
        return kernel.solver(data,arm)
    except FAILURES as exc:
        return dict(**head,method='arithmetic_fallback',error=type(exc).__name__,
                    outer=list(range(len(x))),seen=[])


def replay(data,record):
    """Verify a supplied ledger against the exact input. Bad proofs are rejected."""
    x,h = validate(data)
    assert record['input_sha']==digest(data) and record['arm'] in PLANS
    reason = policy(data,h)
    method = record.get('method')
    if reason or method=='arithmetic_fallback':
        assert method==(reason or 'arithmetic_fallback')
        assert record['outer']==list(range(len(x))) and record['seen']==[]
        return fallback(len(x),method)
    if method is None:
        return kernel.replay(data,record)
    assert record['cycles']==cycles(data['answers'])
    if method=='unit_uniform':
        assert unit_uniform(x,data['answers'])
        ids = list(range(len(x)))
    else:
        assert method=='binary'
        ids = check_binary(x,data['answers'],record)
    assert ids==record['outer']==record['seen']
    if not ids:
        # Every feasible profile has at least one maximizer.
        return fallback(len(x),'conflict_fallback')
    return dict(status='exact',retained=ids,witnessed=ids,unresolved=[])


def checked(data,arm='omit_share'):
    """Return a checked result and ledger. A failed fresh replay excludes nothing."""
    x,h = validate(data)
    record = solver(data,arm)
    try:
        rebuilt = json.loads(json.dumps(record,allow_nan=False))
        return replay(data,rebuilt),rebuilt
    except FAILURES as exc:
        fallback_record = dict(input_sha=digest(data),arm=arm,method='arithmetic_fallback',
                               error=type(exc).__name__,outer=list(range(len(x))),seen=[])
        return fallback(len(x),'arithmetic_fallback'),fallback_record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--separate',action='store_true')
    opt = p.add_mutually_exclusive_group()
    opt.add_argument('--write-proof',type=Path)
    opt.add_argument('--replay',type=Path)
    a = p.parse_args()
    data = json.loads(a.input.read_bytes())
    rows,h = validate(data)
    error = False
    if a.replay:
        try:
            record = m.v.check.load(a.replay)
            out = replay(data,record)
        except FAILURES+(OSError,EOFError,AttributeError,zlib.error):
            out = fallback(len(rows),'invalid_proof')
            record = {}
            error = True
    else:
        if a.write_proof and a.write_proof.exists():
            p.error('Choose a new proof path')
        out,record = checked(data,'omit' if a.separate else 'omit_share')
        if a.write_proof:
            m.v.s.write(a.write_proof,record)
    out.update(plan=record.get('arm'),method=record.get('method','continuous') if record else None,
               row_lp=record.get('tests',0),all_lp=record.get('all_lp',0))
    if 'indices' in record:
        out.update(branches=len(record['indices']),viable=sum(z is None for z in record['conflict']))
    print(json.dumps(dict(turns=1+len(h),**out)))
    if error:
        raise SystemExit(2)


if __name__=='__main__':
    main()
