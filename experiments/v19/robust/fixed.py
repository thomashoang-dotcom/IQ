"""Fixed second-answer reversal. Adapted from the supplied v18 referee diagnostic.
Search uses recorded pairs only. The evaluation profiles are separate."""
from pathlib import Path
import sys,os,subprocess
if not __debug__: raise RuntimeError('Enable assertions')
base=Path(__file__).resolve().parent
repo=base.parents[1]
sys.path.insert(0,str(repo/'v18/scale'))
import run as s
import measure as m
import numpy as np
arms=['single','omit_share','omit']
def flip(h):
    # Pair #2 is the first close pair for both simulated buyers.
    return m.e.flip(h,1)
if len(sys.argv)>3:
    arm=sys.argv[3]
    assert arm in arms
    m.transcript=lambda h,condition:flip(h)
    m.one(Path(sys.argv[2])/f'{arm}.gz','NYC',m.NYC,'flip_second',arm,0,arms.index(arm),int(sys.argv[4]))
    raise SystemExit
out=Path(sys.argv[1]).resolve()/'fixed'
if sys.argv[2]=='run':
    out.mkdir(parents=True,exist_ok=False)
    cpu=max(os.sched_getaffinity(0))
    for arm in arms:
        subprocess.run([sys.executable,'-B',__file__,str(repo),str(out),arm,str(cpu)],check=True)
xx,H,prior,V,cx=s.prepare('NYC')
h=H[m.NYC]
assert len(h)==14 and H['73141-nonlinear']==h
buyers=list(s.evaluate('NYC',H,xx))
assert len(buyers)==2
print('One range and 14 fixed pairs on NYC 73141. Only answer 2 reversed.')
for u in m.g.users('NYC').values():
    if not u['history'].startswith('73141-'):continue
    y=np.asarray(xx)**u['powers']@u['weights']
    close=[i+1 for i,(a,b,z) in enumerate(h) if 1.05*min(y[a],y[b])>=max(y[a],y[b])]
    assert close[0]==2
    a,b,z=h[1]
    print(u['family'],'close replies',close,'relative gap at 2',abs(y[a]-y[b])/min(y[a],y[b]))
found={}
work=[]
for arm in arms:
    r=m.v.check.load(out/f'{arm}.gz')
    assert r['arm']==arm and r['condition']=='flip_second'
    bs=m.branches(flip(h),arm)
    stats,outer,known=list(s.audit_trial(r,bs,m.fingerprints(),xx,prior,V,cx,{}))[-1]
    assert len(outer)==stats['kept'] and stats['exact']==1
    print(arm, 'contradictions',stats['conflicts'],'row LPs',stats['row_lp'],'all LPs',stats['all_lp'],'exact size',len(outer),'seconds',round(stats['elapsed_s'],4))
    found[arm]=outer
    work.append(dict(arm=arm,row_lp=stats['row_lp'],all_lp=stats['all_lp'],exact_size=len(outer),conflicts=stats['conflicts']))
    for tag,key,fam,T,gap in buyers:
        print(' ',fam,'targets',len(T),'missed',sorted(T-outer),'favorite kept',bool(gap.argmin() in outer))
        if arm!='single':assert T<=outer
assert found['omit']==found['omit_share']
clean=set(m.v.check.load(repo/'v18/scale/measured/73141-linear-clean-single-0.gz')['outer'])
assert clean<=found['omit']
print('Exact protected ID sets agree and include all',len(clean),'ordinary clean IDs.')

# An existential post hoc test using the same 14 fixed pairs and actual recorded signs.
# Search over strictly positive integer weights summing to 200, powers all 1/2.
# Example chosen for a large missed-target count. The exact checks below require no optimizer.
import math
masses=[119,2,13,66]
Q=1<<96
def lb(value):
    a,b=float(value).as_integer_ratio()
    return math.isqrt((a*Q*Q)//b)
lo=[sum(w*lb(z) for w,z in zip(masses,row)) for row in xx]
hi=[v+sum(masses) for v in lo]
W=m.e.pairlist(h)
assert all(lo[a]>hi[b] for a,b in W)
assert 20*lo[W[0][0]]>21*hi[W[0][1]]
assert 20*hi[W[1][0]]<21*lo[W[1][1]]
best=max(lo); upper=max(hi)
T={i for i,v in enumerate(lo) if 21*v>=20*upper}
assert all(i in T or 21*y<20*best for i,y in enumerate(hi))
miss=T-found['single']
assert T<=clean<=found['omit_share']
assert (len(T),len(miss))==(109,45)
q,r=W[1]
print('Alternate nonlinear buyer with masses',masses,'all powers 1/2.')
print('Strict true answers match all 14 original replies. First close pair = 2, relative gap',lo[q]/lo[r]-1)
print('targets',len(T),'ordinary kept',len(T)-len(miss),'ordinary missed',len(miss),'protected missed',len(T-found['omit_share']))


from record import table,assess
import hashlib,json
digest=hashlib.sha256(json.dumps(flip(h),separators=(',',':')).encode()).hexdigest()
items=[assess('NYC24',key,fam,digest,len(xx),truth,found['single'],found['omit_share'])
       for tag,key,fam,truth,gap in buyers]
items.append(assess('NYC24','constructed','nonlinear',digest,len(xx),T,found['single'],found['omit_share']))
assert all(item['ordinary_missed']==0 for item in items[:-1])
write=sys.argv[2] in ('run','record')
table(out.parent/'fixed_cases.csv',items,write)
table(out.parent/'fixed_work.csv',work,write)
table(out.parent/'fixed_pairs.csv',[dict(question=j+1,a=a,b=b,truthful=z,recorded=-z if j==1 else z)
       for j,(a,b,z) in enumerate(h)],write)
