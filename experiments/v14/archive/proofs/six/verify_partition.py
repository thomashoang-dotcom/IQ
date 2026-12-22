"""Proof of the complete 500-row partition. Run with python, not python -O.
verify_low first checks the underlying archived certificates and transcript.
"""
from verify_low import X, B, read, pairs, exc, positive, Counter, math, omitted
from pathlib import Path
import csv
D=set(range(500))
excluded=set(map(int,exc))
# At the lower endpoint the row is possible or a dual mixture beats it
# in every column. Theorem 2.4 extends that dual to the full interval.
pre=set()
items=read("range_objects.json")
assert set(map(int,items))==D
for k,r in items.items():
 i=int(k)
 if type(r)==list:
  assert len(r)==6 and sum(r)>0 and all(type(c)==int and c>=0 for c in r)
  y=[sum(a*b for a,b in zip(row,r)) for row in B[2]]
  assert 21*y[i] > 20*(max(y)+sum(r))
  pre.add(i)
 else:
  pi={int(a):b for a,b in r['rivals'].items()}
  assert set(pi)<=D and all(type(m)==int and m>0 for m in pi.values()) and pi
  for j in range(6):
   assert 20*sum(v*B[2][q][j] for q,v in pi.items())>21*sum(pi.values())*(B[2][i][j]+1)
assert len(pre)==481 and excluded<=pre
# Pure profiles are shared across candidate rows and across rivals.
# floor(2^96 x^(a/8)) via three exact integer square roots.
def floor8(x,a):
 n,d=x.as_integer_ratio()
 return math.isqrt(math.isqrt(math.isqrt((n**a<<768)//d**a)))
V={k:[[floor8(x,k) for x in row] for row in X] for k in range(4,13)}
after=set()
single={int(k):v for k,v in read('single.json').items()}
assert len(single)==59 and set(single)<=excluded
# Prove all possible rows and give counterexamples for every proposed
# single universal rival on each of the other feedback-dependent rows.
unrefuted={i:D.copy() for i in excluded-set(single)}
ob=read('compatible.json')
for obj in ob:
 m=obj['mass'];k=obj['eighths'];s=sum(m)
 assert len(k)==len(m)==6 and s>0
 assert all(type(a)==int and a>=0 for a in m) and all(type(a)==int and 4<=a<=12 for a in k)
 lo=[sum(m[j]*V[k[j]][i][j] for j in range(6)) for i in range(500)]
 assert all(lo[a]>lo[b]+s for a,b in pairs)
 mx=max(lo)+s
 after.update(i for i,l in enumerate(lo) if 21*l>20*mx)
 for i in unrefuted:
  unrefuted[i]={q for q in unrefuted[i] if 20*(lo[q]+s)>=21*lo[i]}
assert after==pre-excluded and len(after)==398
assert not any(unrefuted.values())
# For each of the other 59 feedback-dependent exclusions, one particular
# rival beats the candidate under every compatible profile.
for i,obj in single.items():
 pi=obj['anchors'];lam=obj['multipliers'];den=obj['denominator']
 assert len(pi)==1 and list(pi.values())==[den] and type(den)==int and den>0
 q=int(next(iter(pi)));assert q in D and q!=i
 assert len(lam)==len(pairs) and all(type(v)==int and v>=0 for v in lam)
 terms=Counter({q:20*den,i:-21*den})
 for m,(a,b) in zip(lam,pairs):
  terms[a]-=20*m;terms[b]+=20*m
 ids=[a for a,v in terms.items() if v]
 coef=[terms[a] for a in ids]
 for j in range(6):
  def span(k):return [(B[k][a][j],B[k][a][j]+1) for a in ids]
  positive(coef,span(2),span(6),28)
categories={i:('range' if i not in pre else 'possible' if i in after else 'one_rival' if i in single else 'no_one_rival') for i in range(500)}
assert omitted('outer')<=(set(single))
print('Range possible',len(pre),'Final possible',len(after),'Additional exclusions',len(pre-after))
print('One rival suffices for',len(single),'No universally sufficient rival for',len(unrefuted))
print('Impossible online survivors',len(D-after-omitted('outer')))
mask=omitted('outer')
rows=[[str(i),categories[i],str(int(i not in mask))] for i in range(500)]
path=Path(__file__).with_name('partition.csv')
with path.open() as src:assert list(csv.reader(src))==[['row','category','online_kept']]+rows
