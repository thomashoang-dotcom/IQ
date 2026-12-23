"""Count child queries saved by recycling prefix witnesses in the last-turn pool.
Use after last_question.py has replayed or generated all proofs. Standard library only.
"""
import csv, gzip, json, math, sys
from pathlib import Path
if not __debug__ or len(sys.argv)!=2:raise SystemExit('python3 witness_screen.py <proof directory>')
root=Path(sys.argv[1])
prefix=json.loads((root/'prefix.json').read_text())
def load(key):
    return json.loads(gzip.decompress((root/(key+'.gz')).read_bytes()))
X=prefix['X']; H=prefix['answers']
p0=load('prefix')
assert len(H)==13 and p0['seen']==p0['outer']
pairs=list(csv.DictReader((root/'pairs.csv').open()))
assert len(pairs)==32
from enclose import enclosure
def witness(op):
    if op[3]=='profile':
        p,w=op[4]
        p=[32768*i for i in p]
    else:
        assert op[3]=='w'
        p,w=op[4:]
    assert len(w)==len(p)==4 and min(w)>=0 and sum(w)>0
    L,U=zip(*[tuple(sum(v*enclosure(x,k)[side] for x,k,v in zip(row,p,w)) for side in (0,1)) for row in X])
    rows={i for i,z in enumerate(L) if 21*z>=20*max(U)}
    bad=sum(L[i]<U[j] for i,j in H)
    assert bad<=1 and rows<=set(p0['outer']) and op[2] in rows
    return L,U,rows,bad
W=[witness(op) for op in p0['ops'] if op[3] in ('profile','w')]
assert set.union(*(w[2] for w in W))==set(p0['outer'])
def reuse(i,j):
    return set().union(*(rows for L,U,rows,bad in W if bad==0 or L[i]>=U[j]))
def lower(q):
    i,j=int(q['i']),int(q['j'])
    return max(len(reuse(i,j)),len(reuse(j,i)))
# Compute prefix-only lower bounds from the IDs before reading child solutions.
# Any pair is a valid initial incumbent because no child can exceed the prefix.
order=sorted(pairs,key=lambda q:(lower(q),int(q['i']),int(q['j'])))
ub=len(p0['outer']); best=int(order[0]['index']); work=0; evaluated=[]
online_lb=ub
for q in order:
    if lower(q)>=ub:break
    evaluated.append(int(q['index']))
    work+=int(q['row_LPs'])
    if int(q['upper'])<ub:best=int(q['index'])
    ub=min(ub,int(q['upper']))
    online_lb=min(online_lb,max(lower(q),int(q['lower'])))
online_lb=min(online_lb,ub)
# Independent exhaustive audit. Only this pass checks results for skipped pairs.
unresolved=0
for q in pairs:
    k,i,j=map(int,(q['index'],q['i'],q['j']))
    wits=[];sets=[];cost=0
    for side,pair in [('a',[i,j]),('b',[j,i])]:
        key=f'{k:02d}{side}'
        assert json.loads((root/(key+'.json')).read_text())==dict(prefix,answers=H+[pair])
        r=load(key)
        assert set(r['seen'])<=set(r['outer'])<=set(p0['outer'])
        assert len(r['outer'])==int(q[side.upper()+'_rows'])
        assert reuse(*pair)<=set(r['outer'])
        wits.append(set(r['seen'])|reuse(*pair))
        sets.append(set(r['outer']))
        cost+=r['tests']
        unresolved+=len(set(r['outer'])-set(r['seen']))
    assert set.union(*sets)==set(p0['outer']) and max(map(len,sets))==int(q['upper'])
    assert max(map(len,wits))>=int(q['lower']) and cost==int(q['row_LPs'])
    assert lower(q)<=int(q['upper'])
assert ub==min(int(q['upper']) for q in pairs)
def pick(which):
    q,=[q for q in pairs if q[which]=='True']
    return [int(q[k]) for k in ('lower','upper')]
print(json.dumps(dict(case=root.name,profiles=len(W),prefixLP=p0['tests'],prefixRows=len(p0['outer']),
    entropy=pick('entropy_pick'),reinforce=pick('rl_pick'),minimax=[online_lb,ub],chosen=best,
    visited=evaluated,checked=len(evaluated),prunedLP=work,allLP=sum(int(q['row_LPs']) for q in pairs),
    exhaustive=[min(max(int(q['lower']),lower(q)) for q in pairs),min(int(q['upper']) for q in pairs)],
    upper_minimizers=[(int(q['i']),int(q['j'])) for q in pairs if int(q['upper'])==ub],
    unresolved=unresolved)))
