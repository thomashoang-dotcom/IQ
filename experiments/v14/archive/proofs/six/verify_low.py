"""Check existing witness and exclusion certificates against saved serial inputs.
Standard library only. No optimizer, new preferences, scores from a simulator or new study.
"""
from pathlib import Path
from collections import Counter
import base64, gzip, hashlib, json, math, sys, zipfile
from fractions import Fraction
if not __debug__: raise RuntimeError('Run with ordinary Python assertions enabled')
root=Path(__file__).resolve().parent
def read(k):return json.loads((root/k).read_text())
case='synthetic_controlled_n500_structured_nonlinear_s73137_neutral'
for origin in read('source_digests.json').values():
 for file,digest in origin['members'].items():
  assert hashlib.sha256((root/Path(file).name).read_bytes()).hexdigest()==digest
masks=read('recorded_masks.json')
def omitted(k):
 b=base64.b64decode(masks[k],validate=True)
 assert len(b)==63
 return {i for i in range(500) if not(b[i//8]>>(i%8)&1)}
assert omitted('outer')=={355} and not omitted('cuts_removed')
def check_bundle(src):
 with zipfile.ZipFile(src) as z:
  def get(k):
   data=z.read('raw/'+case+'/'+k+'.json.gz')
   return json.loads(gzip.decompress(data).split(b'\n',1)[1])
  v=get('inputs');a=get('IQ-Full')
  assert v['key']==a['input_key']
  t=a['arm']['transcript']
  assert v['case']['opening']=='neutral' and v['case']['trusted']
  assert v['range_answer']=='All my attribute powers lie between 0.5 and 1.5.'
  record={'X':v['features'],'history':[[r['i'],r['j'],r['answer']] for r in t]}
  assert record==read('serial_input.json')
  s=a['arm']['snapshots']['15']
  assert masks=={k:s['packed'][k] for k in ('outer','cuts_removed')}
  print('Original archive matches features, answers and masks.')
if len(sys.argv)>1:check_bundle(sys.argv[1])
data=read('serial_input.json')
X=data['X']
assert len(X)==500 and all(len(r)==6 and all(0<=x<=1 for x in r) for r in X)
t=data['history']
assert len(t)==14 and all(r[2] in (1,-1) for r in t)
pairs=[(i,j) if sign==1 else (j,i) for i,j,sign in t]
def floor4(x,k):
 a,b=float(x).as_integer_ratio()
 return math.isqrt(math.isqrt((a**k<<384)//b**k))
B={k:[[floor4(x,k) for x in r] for r in X] for k in (2,3,4,5,6)}
def witness(i,k,mass):
 assert all(w>=0 for w in mass) and len(mass)==6 and sum(mass)>0
 u=[sum(m*v for m,v in zip(mass,r)) for r in B[k]]
 assert 21*u[i]>20*(max(u)+sum(mass))
 assert all(u[a]>u[b]+sum(mass) for a,b in pairs)
orig=read('low-witnesses.json')
for idx,r in orig.items():
 w=[Fraction() for _ in range(6)]
 for j,v in r['weights']:
  assert w[j]==0 and 0<v<=1
  w[j]=Fraction.from_float(v)
 den=max(a.denominator for a in w)
 assert r['value'] in (.75,1.,1.25)
 witness(int(idx),int(4*r['value']),[int(a*den) for a in w])
more=read('endpoint_witnesses.json')
for idx,r in more.items():
 assert r['exponent'] in (.5,1.5)
 assert sum(r['weight_numerators'])==r['denominator']>0
 witness(int(idx),int(4*r['exponent']),r['weight_numerators'])
def positive(coeff,left,right,depth):
 lo=sum(c*(r[0] if c>0 else l[1]) for c,l,r in zip(coeff,left,right))
 if lo>0:return
 assert depth>0
 mid=[(math.isqrt(l[0]*r[0]),math.isqrt(l[1]*r[1])+1) for l,r in zip(left,right)]
 positive(coeff,left,mid,depth-1)
 positive(coeff,mid,right,depth-1)
exc=read('mixed_proofs.json')
for idx,r in exc.items():
 den=r['denominator'];pi={int(i):v for i,v in r['anchors'].items()};lam=r['multipliers']
 assert all(0<=i<500 for i in pi) and sum(pi.values())==den>0
 assert len(lam)==len(pairs) and all(type(x)==int and x>=0 for x in list(pi.values())+lam)
 terms=Counter({i:20*v for i,v in pi.items()})
 terms[int(idx)]-=21*den
 for m,(a,b) in zip(lam,pairs):
  terms[a]-=20*m;terms[b]+=20*m
 ids=[i for i in terms if terms[i]];coef=[terms[i] for i in ids]
 for j in range(6):
  def span(k):
   return [(B[k][i][j],B[k][i][j]+1) for i in ids]
  positive(coef,span(2),span(6),22)
assert len(orig)==288 and len(more)==74 and len(exc)==83
assert len(set(orig)|set(more)|set(exc))==288+74+83
assert set(map(int,set(orig)|set(more)|set(exc)))<=set(range(500))
assert '355' in exc
print('Verified 362 witnesses and 83 exclusions. The original bounded answer drops only row 355.')
# The explicit v7 prior witness for zero-based row 355 uses features 4 and 6 (one-based).
prior=[row[3]+row[5] for row in B[2]]
assert 21*prior[355] > 20*(max(prior)+2)
assert all(any(p['multipliers']) for p in exc.values())
assert sum(len(p['anchors'])>1 for p in exc.values())==81
print('Row 355 was possible with the range alone. 81 of the stored exclusion proofs use multiple rivals.')
