"""Check the five archived NYC profiles for the common-transcript argument.
No model, optimizer or simulator runs. Python standard library only.
"""
from pathlib import Path
from math import isqrt
from functools import lru_cache
from hashlib import sha256
import base64, gzip, json, sys, zipfile

if not __debug__:
    raise RuntimeError('Run with assertions enabled.')
ROOT = Path(__file__).resolve().parent
CASES = ('linear','mild','strong_concave','strong_convex','mixed')
SIZES = (13,12,42,6,13)
MISSES = (8,7,37,2,9)
N = 17167
S = 1<<96

def decode(b):
    packed = base64.b64decode(b, validate=True)
    assert len(packed)==(N+7)//8
    return [i for i in range(N) if packed[i//8] & (1<<(i%8))]

def extract(src):
    """Read only completed records from the original serial run."""
    out = {}
    with zipfile.ZipFile(src) as z:
        for regime,count,miss in zip(CASES,SIZES,MISSES):
            name = 'stress_nyc_s84031_'+regime
            def fetch(key):
                raw = z.read('raw/'+name+'/'+key+'.json.gz')
                return json.loads(gzip.decompress(raw).split(b'\n',1)[1])
            v=fetch('inputs')
            record=fetch('IQ-Full')
            assert v['key']==record['input_key'] and v['case']['case_id']==name
            assert v['case']['opening']=='neutral' and v['case']['trusted']
            assert v['range_answer']=='All of my attribute powers lie between 0.5 and 1.5.'
            assert v['reference_features'] is None
            a=record['arm']
            ss=a['snapshots']['15']
            p=next(r for r in ss['rows'] if r['output']=='point')
            assert p['range_questions']==1 and p['charged_turns']==15 and p['comparisons']==14
            assert p['volunteered']==p['ties']==p['abstentions']==p['clarifications']==0
            assert p['epsilon']==.05 and p['true_targets']==count and p['missed_targets']==miss
            fav=ss['ranked10'][0]
            assert p['top1_exact'] and p['top1_id']==v['ids'][fav]=='4052420038'
            t=a['transcript']
            assert [r['round'] for r in t]==list(range(1,15))
            e=v['evaluator_only']
            u=e['scores']
            assert len(u)==N and u.index(max(u))==fav
            best=max(u)
            targets=[i for i,val in enumerate(u) if 1.05*val+1e-12>=best]
            common={'X':v['features'],'history':[[r['i'],r['j'],r['answer']] for r in t],
                'weights':e['weights'],'favorite':fav,
                'point':decode(ss['packed']['point']), 'outer':decode(ss['packed']['outer'])}
            if not out:
                out={'common':common,'profiles':{}}
                ids=v['ids']
            assert out['common']==common and v['ids']==ids
            out['profiles'][regime]={'powers':e['powers'],'targets':targets}
    return out

@lru_cache(maxsize=None)
def enclose(x,p):
    """Enclose S x^p by integers, bisecting the exact dyadic exponent."""
    assert 0<=x<=1 and .5<=p<=1.5
    n,d=x.as_integer_ratio()
    assert S%d==0
    v=n*(S//d)
    if x==0 or x==1 or p==1:
        return v,v
    a,b=p.as_integer_ratio()
    # p belongs to [i/b,j/b]. Zero exponent for a strictly positive x gives 1.
    i,j=0,2*b
    low1,high1=S,S
    low2,high2=v*v//S,(v*v+S-1)//S
    while i<a<j:
        m=(i+j)//2
        lo=isqrt(low1*low2)
        hi=isqrt(high1*high2)+1
        if m==a:
            return lo,hi
        if a<m:
            j,low2,high2=m,lo,hi
        else:
            i,low1,high1=m,lo,hi
    raise ValueError('Invalid power')

def verify(bundle):
    d=bundle['common']
    X=d['X']
    assert len(X)==N and all(len(row)==4 for row in X)
    h=d['history']
    assert len(h)==14 and all(0<=i<N and 0<=j<N and s in (-1,1) for i,j,s in h)
    picks=[(i,j) if s==1 else (j,i) for i,j,s in h]
    f=d['favorite']
    assert 0<=f<N
    point=set(d['point'])
    outer=set(d['outer'])
    assert len(point)==5 and len(outer)==5970 and point|outer<=set(range(N))
    w=[u.as_integer_ratio() for u in d['weights']]
    den=max(b for a,b in w)
    mass=[a*(den//b) for a,b in w]
    assert len(mass)==4 and min(mass)>0 and all(den%b==0 for a,b in w)
    D=sum(mass)*S
    sets=[]
    for name,count,miss in zip(CASES,SIZES,MISSES):
        profile=bundle['profiles'][name]
        p=profile['powers']
        assert len(p)==4
        lower=[]; upper=[]
        for row in X:
            bounds=[enclose(x,power) for x,power in zip(row,p)]
            lower.append(sum(v[0]*m for v,m in zip(bounds,mass)))
            upper.append(sum(v[1]*m for v,m in zip(bounds,mass)))
        assert lower[f]>max(y for i,y in enumerate(upper) if i!=f)
        assert all(1000*(lower[i]-upper[j])>15*D for i,j in picks)
        # Tolerance 1/20. Both sides below have denominator 20D.
        inside={i for i in range(N) if 10000*(21*lower[i]-20*upper[f])>20*D}
        outside={i for i in range(N) if 10000*(20*lower[f]-21*upper[i])>20*D}
        assert not inside&outside and len(inside)+len(outside)==N
        assert sorted(inside)==profile['targets'] and len(inside)==count
        assert len(inside-point)==miss and inside<=outer
        sets.append(inside)
        print(name, 'qualifying',count,'point misses',miss)
    assert len(set.union(*sets))==42 and len(set.intersection(*sets))==6
    print('Common strict choices and unique favorite verified. Union 42, intersection 6.')

if __name__=='__main__':
    raw=(ROOT/'five_profiles.json.gz').read_bytes()
    assert sha256(raw).hexdigest()=='65231dda102b3f96fe2e33e788463a8529fc76c68177a6e997fa2383f2da9e80'
    data=json.loads(gzip.decompress(raw))
    if len(sys.argv)>1:
        assert data==extract(sys.argv[1])
        print('Inputs, profiles, comparisons, favorite, masks and labels match the archived records.')
    verify(data)
