"""Optional post-audit for unresolved rows. Never used to rank, skip, or select a pair.
Recheck a possible profile from a different child directly against the new history.
"""
import csv,json,gzip,sys
from pathlib import Path
from enclose import enclosure
from functools import lru_cache
if not __debug__:raise SystemExit('Run without -O')
enclosure=lru_cache(None)(enclosure)
here=Path(__file__).resolve().parent
def check(X,answers,target,p,w):
    assert len(w)==len(p)==4 and all(isinstance(t,int) and t>=0 for t in w) and sum(w)>0
    assert all(type(k) is int and 32768<=k<=98304 for k in p)
    def score(row,side):
        return sum(v*enclosure(x,k)[side] for x,k,v in zip(row,p,w))
    L=score(X[target],0)
    if any(21*L<20*score(x,1) for x in X):return False
    return sum(score(X[i],0)<score(X[j],1) for i,j in answers)<=1
def find(root,key,target):
    q=json.loads((root/(key+'.json')).read_bytes())
    assert q['epsilon']==.05 and q['interval']==[.5,1.5] and len(q['answers'])==14
    considered=set()
    for f in sorted(root.glob('*.gz')):
        if f.stem==key:continue
        for h,op in enumerate(json.loads(gzip.decompress(f.read_bytes()))['ops']):
            if op[3]=='profile':
                p,w=op[4]; p=[32768*i for i in p]
            elif op[3]=='w':
                p,w=op[4:]
            else:continue
            sig=tuple(p+w)
            if sig in considered:continue
            considered.add(sig)
            if check(q['X'],q['answers'],target,p,w):return f.stem,h
    return 'unresolved',''
def rows():
    for i in range(36):
        root=here/f'case{i}'
        for row in csv.DictReader((root/'pairs.csv').open()):
            if not int(row['unresolved']):continue
            for side in 'ab':
                key=f"{int(row['index']):02d}"+side
                r=json.loads(gzip.decompress((root/(key+'.gz')).read_bytes()))
                for t in sorted(set(r['outer'])-set(r['seen'])):
                    yield [i,key,t,*find(root,key,t)]
if __name__=='__main__':
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['case','reply','id','other_ledger','operation'])
    w.writerows(rows())
