"""Internal nonbinary kernel for the four-feature solver. Use solve.py as the public API."""
from contextlib import contextmanager
from pathlib import Path
import sys, math, json, argparse, time, os, hashlib
import importlib.util
ROOT=Path(__file__).resolve().parents[2]
if not __debug__:
    raise RuntimeError('Run with Python assertions enabled')
spec=importlib.util.spec_from_file_location('legacy_transfer',ROOT/'v19/transfer/solve.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
m,e,np=base.m,base.e,base.np
digest,validate=base.digest,base.validate
from proof import verify

def power_bounds(x):
    """Tight outward enclosure of 2^96 times x^(k/2) for k in {1,2,3}."""
    if type(x) is not float or not 0<=x<=1:
        raise ValueError('Expected a finite binary64 benefit in [0,1]')
    a,b=x.as_integer_ratio()
    result=[]
    for k in (1,2,3):
        n,d=a**k<<192,b**k
        low=math.isqrt(n//d)
        result.append((low,low+int(low*low*d != n)))
    return tuple(result)

@contextmanager
def use_enclosures():
    """Bind only this engine's endpoint routines for a serial request."""
    modules=(verify,m.v.s,m.v,m.g,m.finish_check)
    initial=[mod.power_bounds for mod in modules]
    rows=m.v.check.ROWS
    try:
        for mod in modules:
            mod.power_bounds=power_bounds
        yield
    finally:
        for mod,old in zip(modules,initial):
            mod.power_bounds=old
        m.v.check.ROWS=rows

def binary(x):
    return all(v in (0.,1.) for row in x for v in row)

def solver(data, arm='omit_share'):
    x,h=validate(data)
    if binary(x):
        raise ValueError("Use solve.py for binary inputs")
    with use_enclosures():
        return base.solver(data,arm)

def replay(data,r):
    with use_enclosures():
        return base.replay(data,r)
