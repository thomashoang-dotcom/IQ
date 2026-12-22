"""Independent audit of one archived membership partition. Supply the original serial ZIP as the sole argument."""
from pathlib import Path
import json, gzip, zipfile, base64, csv
from collections import Counter
from math import isqrt
from functools import lru_cache
import numpy as np
import sys
if not __debug__: raise RuntimeError("Use normal assertions")
work=Path(__file__).resolve().parent
def grab(name):return json.loads((work/(name+'.json')).read_text())
a=zipfile.ZipFile(sys.argv[1])
def get(k):
 s='raw/synthetic_controlled_n500_structured_nonlinear_s73137_neutral/'+k+'.json.gz'
 return json.loads(gzip.decompress(a.read(s)).partition(b'\n')[2])
ar=get('IQ-Full')['arm'];xm=get('inputs');X=xm['features'];D=set(range(500))
assert xm['case']['opening']=='neutral'
winners=[(r['i'],r['j']) if r['answer']==1 else (r['j'],r['i']) for r in ar['transcript']]
assert len(winners)==14 and all(r['answer'] in [1,-1] for r in ar['transcript'])
def removed(k):
 b=ar['snapshots']['15']['packed'][k]
 return set(np.where(np.unpackbits(np.frombuffer(base64.b64decode(b),dtype=np.uint8),bitorder='little')[:500]==0)[0])
assert removed('cuts_removed')==set() and removed('outer')=={355}
# x^(i/8) enclosed by integer eighth root checked by direct integer powers
H=1<<81
def lo(x,k):
 p,q=x.as_integer_ratio()
 b=p**k*H**8
 c=q**k
 l=isqrt(isqrt(isqrt(b//c)))
 assert l**8*c<=b<(l+1)**8*c
 return l
Y=np.array([[[lo(x,k) for x in row] for row in X] for k in range(4,13)],dtype=object)
prior=set()
for k,v in grab('range_objects').items():
 i=int(k)
 if type(v)==list:
  assert min(v)>=0 and sum(v)>0
  y=Y[0]@np.array(v,dtype=object)
  assert max(y)+sum(v)<21*y[i]//20
  prior.add(i)
 else:
  q=v['rivals']
  assert min(q.values())>0
  t=sum(m*Y[0,int(z),:] for z,m in q.items())
  assert min(20*t-21*(Y[0,i,:]+1)*sum(q.values()))>0
print('prior',len(prior))
# Vectorized lower utility matrix with exact integers
profiles=grab('compatible')
XX=np.column_stack([Y[np.array(r['eighths'])-4,:,np.arange(6)].T@np.array(r['mass'],dtype=object) for r in profiles])
S=np.array([sum(r['mass']) for r in profiles],dtype=object)
assert all(min(r['mass'])>=0 and max(r['mass'])>0 and min(r['eighths'])>=4 and max(r['eighths'])<=12 for r in profiles)
assert all(min(XX[i,:]-XX[j,:]-S)>0 for i,j in winners)
possible=set(np.flatnonzero((21*XX>20*(XX.max(axis=0)+S)).any(axis=1)))
print('possible',len(possible))
sing={int(i):r for i,r in grab('single').items()}
mix={int(i):r for i,r in grab('mixed_proofs').items()}
assert possible==prior-set(mix) and set(mix)<=prior and set(sing)<=set(mix)
for i in set(mix)-set(sing):
 assert (21*XX[i,:]>20*(XX+S)).any(axis=1).all()
print('no single',len(set(mix)-set(sing)))
depth_max=0
# Independently use chord error ≤ 3h²/8, from sup_{x in [0,1]} x^p log(x)^2 <=16/e^2 <3
# for 1/2<=p<=3/2. Only positive coefficients contribute chord errors.
def chord(grid,L,R,depth=0):
 global depth_max
 depth_max=max(depth_max,depth)
 def lower(a):
  return sum(v*(lo if v>=0 else hi) for v,(lo,hi) in zip(grid,a))
 if min(lower(L),lower(R))*(8<<2*depth)>3*sum(max(0,t) for t in grid)*H:return
 assert depth<30
 mid=[(isqrt(p*r),isqrt(q*s)+1) for (p,q),(r,s) in zip(L,R)]
 chord(grid,L,mid,depth+1);chord(grid,mid,R,depth+1)
for records in [sing,mix]:
 for i,r in records.items():
  ids=Counter()
  for q,c in r['anchors'].items():
   assert 0<=int(q)<500 and c>0
   ids[int(q)]+=20*c
  assert sum(ids.values())==20*r['denominator']>0
  assert records is mix or len(ids)==1
  ids[i]-=21*r['denominator']
  assert min(r['multipliers'])>=0 and len(r['multipliers'])==len(winners)
  for (p,q),c in zip(winners,r['multipliers']):ids[q]+=20*c;ids[p]-=20*c
  for j in range(6):
   def bound(k):return [(Y[k,i,j],Y[k,i,j]+1) for i in ids]
   chord(list(ids.values()),bound(0),bound(-1))
 print('verified',len(records),'max chord recursion depth',depth_max)
with (work/'partition.csv').open() as src:
 tags=list(csv.DictReader(src))
 assert len(tags)==500
 for i,row in enumerate(tags):
  assert int(row['row'])==i
  assert int(row['online_kept'])==(i!=355)
  assert row['category']==('range' if i not in prior else 'possible' if i in possible else 'one_rival' if i in sing else 'no_one_rival')
print('all good')
