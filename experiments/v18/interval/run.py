"""Wrong-range sensitivity, extending the supplied v17 interval diagnostic."""
from pathlib import Path
import sys, math, json, csv, collections, gzip, itertools, argparse, io, platform, hashlib
D=Path(__file__).resolve().parent
E=D.parents[1]
sys.path.insert(0,str(E/'v16/core'))
import certified as c
from certified import np
Q=1<<96

def read(f):return json.loads(f.read_bytes())
def bound(x,k):
    a,b=float(x).as_integer_ratio()
    y=(Q**16*a**k)//b**k
    for _ in range(4): y=math.isqrt(y)
    return y,y+1

def positive(terms,k):
    active=[(x,w) for x,w in terms.items() if w and x]
    if not active:return False
    stack=[([bound(x,k) for x,w in active],[bound(x,24) for x,w in active],0)]
    while stack:
        L,R,d=stack.pop()
        if sum(w*(r[0] if w>0 else l[1]) for l,r,(x,w) in zip(L,R,active))>0:continue
        if d>=20:return False
        M=[(math.isqrt(a*f),math.isqrt(b*g)+1) for (a,b),(f,g) in zip(L,R)]
        stack.extend(((L,M,d+1),(M,R,d+1)))
    return True

def check(X,H,k,x,record):
    pi,lam=record['rivals'],record['answers']
    assert len(lam)==len(H) and pi
    assert all(type(q)==int and 0<=q<len(X) and type(w)==int and w>0 for q,w in pi)
    assert all(type(w)==int and w>=0 for w in lam)
    for col in X.T:
        terms=collections.defaultdict(int)
        for q,w in pi:terms[col[q]]+=20*w
        for (a,b),w in zip(H,lam):
            if w:
                terms[col[b]]+=20*w
                terms[col[a]]-=20*w
        terms[col[x]]-=21*sum(w for _,w in pi)
        if not positive(terms,k):return False
    return True

def propose(X,H,Z,ids,k,x,omit):
    active=[i for i in range(len(H)) if i!=omit]
    a,b=np.asarray(H)[active].T
    A=np.vstack([Z[ids],Z[b]-Z[a]])
    n=len(A)
    sol=c.v.lp(np.r_[np.zeros(n),-1.],A_ub=np.c_[-A.T,np.ones(Z.shape[1])],b_ub=-1.05*Z[x],
         A_eq=np.r_[np.ones(len(ids)),np.zeros(len(active)+1)][None,:],b_eq=[1.],bounds=[(0,None)]*n+[(None,None)])
    if not sol.success or sol.fun>=-1e-8:return
    masses=[max(0,round(z*2**40)) for z in sol.x[:-1]]
    ans=[0]*len(H)
    for i,w in zip(active,masses[len(ids):]):ans[i]=w
    proof=dict(answers=ans,rivals=[[q,w] for q,w in zip(ids,masses) if w])
    if proof['rivals'] and check(X,H,k,x,proof):return proof

def feasible(X,H,profile):
    if not profile:return False
    powers,mass=profile
    assert len(mass)==len(powers)==4 and all(p in (16,20,24) for p in powers)
    assert all(type(w)==int and w>=0 for w in mass) and sum(mass)>0
    if powers==[16]*4:return c.consistency.valid_unit(X,dict(cuts=H,strict=[]),mass)
    def gap(a,b):
        return sum(w*(bound(X[a,j],powers[j])[0]-bound(X[b,j],powers[j])[1]) for j,w in enumerate(mass) if w)
    return all(gap(a,b)>=0 for a,b in H)

def profile(X,H):
    spec=dict(cuts=H,strict=[])
    for pw in itertools.product((16,20,24),repeat=4):
        w=c.consistency.propose_unit(X**(np.asarray(pw)/16),spec,c.v)
        if w and feasible(X,H,[list(pw),w]):return [list(pw),w]

def constructed(X,H):
    w=[5,2000,1,300]
    lower=[sum(t*math.isqrt((a<<192)//b) for t,(a,b) in zip(w,(float(x).as_integer_ratio() for x in row))) for row in X]
    assert all(lower[a]>lower[b]+sum(w) for a,b in H)
    top=max(lower)
    targets={i for i,t in enumerate(lower) if 21*t>=20*(top+sum(w))}
    assert len(targets)==649 and sum(t+sum(w)>=top for t in lower)==1
    assert all(i in targets or 21*(t+sum(w))<20*top for i,t in enumerate(lower))
    return (np.sqrt(X)@w/sum(w),targets)

def audit(out,generate):
    def table(name,rows):
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
        f=out/(name+'.csv')
        if generate:f.write_bytes(buf.getvalue().encode())
        else:assert f.read_bytes()==buf.getvalue().encode(),name
    if generate:out.mkdir(parents=True,exist_ok=False)
    records=[];work=[]
    def trial(tag,X,H,k,ids,users):
        assert len(H)==14 and 8<=k<=16
        f=out/(tag+'.gz')
        if generate:
            bundle=dict(compatible=profile(X,H),proofs={},H=H,k=k)
        else:
            bundle=json.loads(gzip.decompress(f.read_bytes()))
            assert bundle['H']==H and bundle['k']==k
        power=bundle['compatible']
        proofs=bundle['proofs']
        if power:assert feasible(X,H,power)
        Z=(X[:,:,None]**np.linspace(k/16,1.5,17)).reshape(len(X),-1) if generate else None
        stats=collections.Counter();memo={}
        def step(x,i):
            key=f'{x}/{i}'
            if generate:proofs[key]=propose(X,H,Z,ids,k,x,i)
            proof=proofs[key];stats['lp']+=1
            if proof:
                assert (i<0 or proof['answers'][i]==0) and check(X,H,k,x,proof)
                return {j for j,w in enumerate(proof['answers']) if w}
        def row(x):
            s=step(x,-1)
            if s is None:return (False,False)
            stats['ordinary']+=1;stats['first_support']+=len(s)
            # An additional trial is useful only for an index that still hits every known proof.
            while s:
                q=step(x,min(s))
                if q is None:return True,False
                s.intersection_update(q)
            stats['protected']+=1
            return True,True
        for name,truth,y,inside in users:
            assert all(y[a]>y[b] for a,b in H)
            T=[int(x) for x in np.flatnonzero(1.05*y>=y.max()-1e-12)]
            if power:
                for x in T:
                    if x not in memo:memo[x]=row(x)
                lost=[x for x in T if memo[x][0]]
                robust=[x for x in T if memo[x][1]]
                if inside:assert not lost
            else:lost=robust=[]
            records.append(dict(study=tag,buyer=name,truth=truth,lower=k/16,upper=1.5,turns=15,inside=int(inside),
                guard='unit' if power and power[0]==[16]*4 else ('nonlinear' if power else 'unknown'),
                targets=len(T),ordinary_lb=len(lost) if power else '',protected_lb=len(robust) if power else '',
                target_ids=' '.join(map(str,T)),ordinary_ids=' '.join(map(str,lost)),protected_ids=' '.join(map(str,robust))))
        assert stats['lp']==len(proofs)
        work.append(dict(study=tag,unique_targets=len(memo),lp=stats['lp'],ordinary=stats['ordinary'],
                         first_support=stats['first_support'],protected=stats['protected']))
        if generate:
            tmp=f.with_suffix('.tmp')
            tmp.write_bytes(gzip.compress(json.dumps(bundle,sort_keys=True).encode(),mtime=0))
            tmp.replace(f)
    base=E/'v14/nyc'
    catalog=read(base/'proof/catalog.json')
    X=np.array(catalog['X'])
    H=[[a,b] if ans==1 else [b,a] for a,b,ans in catalog['history']]
    ids=[]
    for i in np.argsort(-X.sum(1),kind='stable'):
        if not ids or not (X[ids]>=X[i]).all(1).any():ids.append(int(i))
    assert len(ids)==83
    y,correct=constructed(X,H)
    assert set(np.flatnonzero(1.05*y>=y.max()-1e-12))==correct
    for k in range(8,17):
        users=[('square_root','nonlinear',y,k==8)]
        for key,u in read(base/'evaluation.json').items():
            if u['history']=='s84031':
                P=u['powers']
                users.append((key.split('84031_')[-1],'linear' if min(P)==max(P)==1 else 'nonlinear',
                              (X**P)@u['weights'],min(P)>=k/16))
        trial('nyc24_%02d'%k,X,H,k,ids,users)
        print(records[-len(users)]['lower'],records[-len(users)]['ordinary_lb'],records[-len(users)]['protected_lb'],work[-1],flush=True)
    X=np.array(read(E/'transfer/fixture.json')['X'])
    cases=collections.defaultdict(list)
    with (E/'v17/adaptive/measured/questions.csv').open() as g:
        for r in csv.DictReader(g):
            if r['condition']=='clean':
                i,j=int(r['a']),int(r['b'])
                cases[r['arm'],int(r['index'])].append([i,j] if r['recorded']=='1' else [j,i])
    assert len(cases)==108
    for (arm,i),h in sorted(cases.items()):
        u=read(E/'transfer/cases'/('i%02d.json'%i))
        trial('nyc23_%s_%02d'%(arm,i),X,h,16,list(range(len(X))),[(str(u['seed']),u['truth'],np.array(u['scores']),min(u['P'])>=1)])
    table('cases',records);table('effort',work)
    table('summary',[{k:r[k] for k in list(r)[:11]} for r in records if r['buyer']=='square_root'])
    for family in ('linear','nonlinear'):
        g=[r for r in records if r['study'].startswith('nyc23') and r['truth']==family]
        print(family,len(g),collections.Counter(r['guard'] for r in g),[(r['study'],r['ordinary_lb'],r['protected_lb']) for r in g if r['ordinary_lb']])
    if generate:
        (out/'runtime.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),scipy=__import__('scipy').__version__,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
    assert read(out/'runtime.json')['script']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--verify',action='store_true');g.add_argument('--run',action='store_true')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if args.run and not args.out:ap.error('A new results directory is required.')
    audit(args.out or D/'measured',args.run)
