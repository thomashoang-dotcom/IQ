"""Post hoc search for unresolved rows. Keep the primary comparison separate."""
from inference import *
from scipy.optimize import minimize

def active_branches(h,proof,output,x,X):
    bs=[h] if output=='observed' else [h[:i]+h[i+1:] for i in range(len(h))]
    active={i for i,l in enumerate(proof['conflict']) if not l}
    for t,b,px,op,*obj in proof['ops']:
        if op=='cut':
            cut,pi,lam=obj
            if all(X[x][a]<=X[k][a] for a,k in enumerate(cut)):
                support={p for p,l in zip(engine.pairlist(bs[b]),lam) if l}
                active-={i for i,g in enumerate(bs) if support<=set(engine.pairlist(g))}
        if op=='e' and px==x:active.discard(b)
    assert active
    return {i:bs[i] for i in sorted(active)}

def witness(c,cx,x,h,solver):
    def matrix(p):
        return np.vstack([1.05*c.X[x]**p-solver.r**p,solver.u**p-solver.v**p])
    def margin(z):return matrix(z[:4])@z[4:8]-z[8]
    simplex=engine.v.s.simplex
    rng=np.random.default_rng(170000+x)
    for j in range(4):
        p=rng.uniform(.5,1.5,4)
        a=simplex(matrix(p))
        if not a.success:continue
        ans=minimize(lambda z:-z[8],np.r_[p,a.x],method='SLSQP',bounds=[(.5,1.5)]*4+[(0,1)]*4+[(-1,1)],
                    constraints=[dict(type='ineq',fun=margin),dict(type='eq',fun=lambda z:z[4:8].sum()-1)],
                    options=dict(maxiter=250,ftol=1e-11))
        if not np.isfinite(ans.x).all():continue
        q=np.rint(ans.x[:4]*65536).astype(int)
        fit=simplex(matrix(q/65536))
        if not fit.success or fit.fun>=-1e-10:continue
        w=np.rint(fit.x[:4]*1e12).astype(int).tolist()
        try:cx.witness(x,solver.choices,q.tolist(),w)
        except AssertionError:continue
        return [q.tolist(),w]
def search(c,cx,x,h):
    t=time.perf_counter()
    solver=engine.Refine(c,cx,h)
    proposal=witness(c,cx,x,h,solver)
    modified=0
    if proposal:result=['w',*proposal]
    else:
        original=cx.leaf
        def ensure_rival(x,choices,box,pi,lam):
            # A strict contradiction can admit zero total rival weight. Add
            # one unit and demand that the entire bound still verifies.
            nonlocal modified
            if not pi:
                pi.append([0,1])
                modified+=1
            return original(x,choices,box,pi,lam)
        with patch.object(cx,'leaf',ensure_rival):
            tree=solver.branch(x)
        result=['e',tree] if tree else ['open']
    return dict(result=result,seconds=time.perf_counter()-t,modified=modified,boxes=solver.stats['boxes'])

def extend(out,judges,generate):
    X=old.fixture['X']
    if generate:
        engine.initialize(X)
        cx=engine.cx
        data=dict(version=sha(Path(__file__).read_bytes()),proofs={})
    else:
        cx=engine.v.Checker(X,engine.v.finish.cover(np.asarray(X)))
        data=read(out/'secondary.gz')
        assert data['version']==sha(Path(__file__).read_bytes())
    extras={}
    results={}
    seen_keys=set()
    logs=[]
    for (tag,output),(S,W,sec,n,fb) in judges.items():
        live,known=set(S),set(W)
        dt=0.
        if not fb and S-W:
            rec=read(out/'proofs'/(tag+'.gz'))
            proof=rec['observed' if output=='observed' else 'omit_share']
            for x in sorted(S-W):
                active=active_branches(rec['history'],proof,output,x,X)
                excluded=set()
                for i,h in active.items():
                    k=f'{tag}_{output}_{x}_{i}'
                    seen_keys.add(k)
                    if generate:data['proofs'][k]=search(engine.c,cx,x,h)
                    item=data['proofs'][k]
                    act,*args=item['result']
                    assert item['seconds']>0
                    dt+=item['seconds']
                    logs.append(dict(history=tag,output=output,row=x,branch=i,decision=act,
                                    seconds=item['seconds'],boxes=item['boxes'],empty_rival_trials=item['modified']))
                    choices=engine.pairlist(h)
                    if act=='w':
                        cx.witness(x,choices,*args)
                        known.add(x)
                        break
                    elif act=='e':
                        cx.exclude(x,choices,*args)
                        excluded.add(i)
                    else:assert act=='open'
                if excluded==set(active):live.remove(x)
            assert known<=live and W<=known and live<=S
        results[tag,output]=(live,known,sec+dt,n,fb)
        extras[tag,output]=dt
    assert set(data['proofs'])==seen_keys
    if generate:save(out/'secondary.gz',pack(data))
    return results,extras,logs
