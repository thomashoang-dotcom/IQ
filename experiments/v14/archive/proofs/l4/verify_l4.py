"""Integer proof checker. Input folder from restore_inputs.py. Requires NumPy.
The final decisions use exact inequalities. Floats are used to load the original
binary64 observations, scale by exact powers of two and guess integer roots.
Every suggested root is checked by squaring integers. No LP library is needed.
"""
from pathlib import Path
from hashlib import sha256
import csv, sys, json
import numpy as np
base=Path(__file__).resolve().parent
cache=Path(sys.argv[1])
Q=2**22
def check(ok,label):
 if not ok: raise ValueError(label)
def intervals(x,p):
 check(np.all((x>=0)&(x<=1)),'invalid benefits')
 # Scalings by 2^22, 2^44 are exact on [0,1]. Int cast is floor there.
 ll=(x*Q).astype(np.int64); hh=ll+1
 m=p!=2
 if np.any(m):
  y=x[:,m]; u=(y*(Q*Q)).astype(np.int64)
  r=np.sqrt(u).astype(np.int64)
  check(np.all((r*r<=u)&(u<(r+1)*(r+1))), 'integer root')
  mask=p[m]==3
  if np.any(mask):
   a=(ll[:,p==3]*r[:,mask])//Q
   b=(hh[:,p==3]*(r[:,mask]+1)+Q-1)//Q
  ll[:,m]=r;hh[:,m]=r+1
  if np.any(mask): ll[:,p==3]=a;hh[:,p==3]=b
 check(np.all((ll>=0)&(ll<=hh)&(hh<=Q+4)), 'enclosure failure')
 return ll,hh

def verify(row):
 name=row['case_id']
 m=json.loads((cache/(name+'.json')).read_text())
 w=json.loads((base/'witnesses'/(name+'.json')).read_text())
 n,d=int(row['n']),int(row['d'])
 X=np.load(cache/(name+'.npy'),mmap_mode='r',allow_pickle=False)
 check(X.shape==(n,d) and X.dtype==np.dtype('<f8') and X.flags.c_contiguous,'matrix layout')
 check(name==w['case']==m['case'] and sha256(memoryview(X).cast('B')).hexdigest()==row['numeric_sha256']==m['numeric_sha256']==w['matrix'],'catalog hash')
 check(sha256((cache/(name+'.json')).read_bytes()).hexdigest()==expected[name], 'transcript digest')
 check(m['range']==[.5,1.5] and not m['ties'] and len(m['wins'])==14,'range or choices')
 check(m['n']==n and m['d']==d and len(m['transcript'])==14, 'record dimensions')
 signed=[]
 for item in m['transcript']:
  i,j,a=(item[k] for k in ('i','j','answer'))
  check(0<=i<n and 0<=j<n and a in (-1,1), 'signed choice')
  signed.append([i,j] if a==1 else [j,i])
 check(signed==m['wins'], 'comparison orientations')
 check(len(m['orders'])==int(row['mass_orders'])==2 and len(m['curvature'])==int(row['curvature']) and not int(row['mass_ratios']), 'opening')
 v=w['coefficients']; s=sum(v); p=w['twice_power']
 check(len(v)==len(p)==d and all(type(x)==int and x>=0 for x in v) and 0<s and (Q+4)*s<2**63, 'nonnegative masses, correct shape and safe 64-bit sums')
 check(all(type(q)==int and q in (1,2,3) for q in p),'powers')
 check(all(p[i]=={'convex':3,'concave':1}[t] for i,t in m['curvature']), 'curvature')
 order=min(v[i]-v[j] for i,j in m['orders'])
 check(order>0,'mass order')
 v=np.array(v,dtype=np.int64);p=np.array(p,dtype=np.int64)
 lo=[];hi=[]
 for offset in range(0,n,128):
  a,b=intervals(X[offset:offset+128],p)
  lo.extend((a@v).tolist());hi.extend((b@v).tolist())
 # These are now Python integers, including all products below.
 gap=min(lo[i]-hi[j] for i,j in m['wins'])
 surplus=21*min(lo)-20*max(hi)
 check(gap>0 and surplus>0, 'failed to certify all answers and targets')
 check(100000*gap>4*s*Q and 100000*order>4*s and 1000*surplus>40*s*Q,'claimed uniform lower margins')
 return dict(case=name,n=n,d=d,terms=s,weight_order_numerator=order,answer_numerator=gap,answer_denominator=Q*s,
   target_numerator=surplus,target_denominator=20*Q*s,witness_rows=n)
expected=json.loads((base/'transcript_sha256.json').read_text())
rows=[verify(row) for row in csv.DictReader((base/'l4_operator.csv').open())]
check(len(rows)==len(set(r['case'] for r in rows))==9 and sum(r['n'] for r in rows)==90000,'missing cases')
a=csv.DictWriter(sys.stdout,fieldnames=rows[0]);a.writeheader();a.writerows(rows)
