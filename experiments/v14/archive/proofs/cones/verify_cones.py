"""Exact algebraic verification of positive lifts on three stored matrices.
Run with Python 3 and NumPy. Optional argument is the original serial ZIP.
np.object_ matrix products use arbitrary-precision Python integers here.
"""
import sys, zipfile, gzip, json, csv
from pathlib import Path
import numpy as np
from fractions import Fraction as F
from hashlib import sha256
base=Path(__file__).resolve().parent
index=json.loads((base/'index.json').read_text())
def check(cond,label):
 if not cond:raise ValueError(label)
def audit(X,B):
 n,d=X.shape
 check(X.dtype==np.dtype('<f8') and X.shape==(128,500) and np.isfinite(X).all() and X.min()>=0 and X.max()<=1,'feature domain')
 check(B.shape==(d,n) and B.dtype==np.dtype('<i8') and B.min()>0,'positive lift')
 # X = A / q with q an exact power of two. Float multiplication by q
 # moves only the exponent and int() is exact because every product is integral.
 q=max(float(z).as_integer_ratio()[1] for z in X.flat)
 A=np.array([[int(float(z)*q) for z in row] for row in X],object)
 H=B.astype(object)
 check(type(A[0,0]) is int and type(H[0,0]) is int,'requires arbitrary precision integers')
 scale=10**12
 # G = 11^T + I/20. E = X B/scale - G. ||inv(G)||_inf < 40.
 E=A@H-q*scale
 for i in range(n): E[i,i]-=q*(scale//20)
 norm=max(sum(abs(v) for v in row) for row in E)
 eta=F(40*norm,q*scale)
 b=min(H.flat);m=max(sum(r) for r in H)
 check(eta<1 and m*eta < b*(1-eta),'strict positivity after exact correction')
 check(eta<F(4,10**7) and F(b,scale)>F(5,10**4) and F(m,scale)*eta/(1-eta)<F(2,10**6),'quoted bounds')
 return dict(norm_upper=str(eta),minimum_coefficient=str(F(b,scale)),correction_upper=str(F(m,scale)*eta/(1-eta)))
arc=zipfile.ZipFile(sys.argv[1]) if len(sys.argv)>1 else None
def get(k):
 return json.loads(gzip.decompress(arc.read(k)).split(b'\n',1)[1])
records=json.loads((base/'recorded.json').read_text())
def checkcase(s,X,name):
 observed=records[s]
 if arc:
  inp=get('raw/'+s+'/inputs.json.gz'); method=get('raw/'+s+'/IQ-Full.json.gz')
  check(inp['key']==method['input_key'],'arm identity')
  check(np.asarray(inp['features'],dtype='<f8').tobytes()==X.tobytes(),'visible inputs')
  t=method['arm']
  outer=next(r for r in t['snapshots']['15']['rows'] if r['output']=='outer')
  check(observed==dict(matrix=name,opening=inp['case']['opening'],range_answer=inp['range_answer'],
        transcript=t['transcript'],volunteered=outer['volunteered'],returned=outer['returned']),'archived records')
 check(observed['matrix']==name,'catalog identity')
 check(observed['opening']=='neutral' and observed['range_answer']=='All my attribute powers lie between 0.5 and 1.5.','opening and range')
 check(len(observed['transcript'])==14,'budget')
 # Verify that the actual oriented choices form a strict DAG.
 n=len(X); live=set(range(n))
 edges=[]
 for v in observed['transcript']:
  check(v['answer'] in (1,-1),'no ties')
  i,j=v['i'],v['j'];check(i in live and j in live,'choice indices')
  edges.append((i,j) if v['answer']==1 else (j,i))
 while live:
  sources=live-{j for i,j in edges if i in live}
  check(len(sources),'transcript cycle')
  live-=sources
 check(observed['returned']==n and observed['volunteered']==0,'archived count')
check(len(records)==21 and set(records)=={case for uses in index.values() for case in uses},'transcript coverage')
results=[]
for name,cases in index.items():
 with np.load(base/(name[:10]+'.npz'),allow_pickle=False) as a:
  X,B=a['X'],a['B']
 check(sha256(X.tobytes()).hexdigest()==name,'matrix digest')
 stats=audit(X,B)
 for case in cases:checkcase(case,X,name)
 results.append(dict(matrix_sha256=name,uses=len(cases),**stats))
check(len(results)==3 and sum(r['uses'] for r in results)==21,'distinct catalogs')
w=csv.DictWriter(sys.stdout,fieldnames=results[0]);w.writeheader();w.writerows(results)
