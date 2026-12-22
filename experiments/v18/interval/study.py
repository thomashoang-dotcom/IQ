"""Run the interval audit and its consistency and proof reuse extensions."""
from run import *
def contradiction(X,H):
    a,b=np.array(H).T
    lift=(X[:,:,None]**np.linspace(1,1.5,17)).reshape(len(X),-1)
    sol=c.v.lp(np.r_[np.zeros(len(H)),-1.],A_ub=np.c_[(lift[a]-lift[b]).T,np.ones(lift.shape[1])],
        b_ub=np.zeros(lift.shape[1]),A_eq=np.r_[np.ones(len(H)),0][None,:],b_eq=[1],bounds=[(0,None)]*len(H)+[(None,None)])
    if sol.success and sol.fun<0:return [max(0,round(z*2**40)) for z in sol.x[:-1]]

def confirm(X,H,w):
    if not w:return False
    assert len(w)==len(H) and all(type(x)==int and x>=0 for x in w)
    for col in X.T:
        terms=collections.defaultdict(int)
        for (a,b),z in zip(H,w):terms[col[b]]+=z;terms[col[a]]-=z
        if not positive(terms,16):return False
    return True

def margin(X,H,k,x,proof):
    # For p below k/16, a negative term -a*t^p loses at most
    # a*(sqrt(t)-t^(k/16)) from the value at k/16. Positive terms only help.
    for col in X.T:
        terms=collections.defaultdict(int)
        for q,w in proof['rivals']:
            terms[col[q]]+=20*w
            terms[col[x]]-=21*w
        for (a,b),w in zip(H,proof['answers']):
            terms[col[a]]-=20*w;terms[col[b]]+=20*w
        if sum(w*bound(t,k if w>0 else 8)[0 if w>0 else 1] for t,w in terms.items() if w)<=0:return False
    return True

def extension(out,save):
    def load(name):return json.loads(gzip.decompress((out/name).read_bytes()))
    f=out/'extension.gz'
    book=dict(conflicts={},sample={}) if save else load(f.name)
    X=np.asarray(read(E/'transfer/fixture.json')['X'])
    with (out/'cases.csv').open() as g:
        uncertain=[r['study'] for r in csv.DictReader(g) if r['guard']=='unknown']
    for key in uncertain:
        H=load(key+'.gz')['H']
        if save:book['conflicts'][key]=contradiction(X,H)
        assert confirm(X,H,book['conflicts'][key])
    print('Resolved by continuous contradictions',uncertain)
    X=np.array(read(E/'v14/nyc/proof/catalog.json')['X'])
    H=load('nyc24_08.gz')['H']
    ids=[]
    for i in np.argsort(-X.sum(1),kind='stable'):
        if not ids or not (X[ids]>=X[i]).all(1).any():ids.append(int(i))
    _,targets=constructed(X,H)
    rows=[]
    sample=np.random.default_rng(180317).choice(len(X),256,replace=False).tolist()
    for k in (9,10,12,16):
        accepted=quick=refined=0
        Z=(X[:,:,None]**np.linspace(k/16,1.5,17)).reshape(len(X),-1) if save else None
        for x in sample:
            key=f'{k}/{x}'
            if save:book['sample'][key]=propose(X,H,Z,ids,k,x,-1)
            proof=book['sample'][key]
            if proof is None:continue
            assert check(X,H,k,x,proof)
            accepted+=1
            easy=margin(X,H,k,x,proof)
            if easy:quick+=1
            if easy or check(X,H,8,x,proof):
                refined+=1
                assert x not in targets
        main=load('nyc24_%02d.gz'%k)
        # An old certificate valid on the whole enlarged interval cannot exclude any true target.
        for key,r in main['proofs'].items():
            x=int(key.split('/')[0])
            if r and x in targets:assert not margin(X,H,k,x,r)
        rows.append(dict(lower=k/16,rows=len(sample),narrow_verified=accepted,endpoint_bound=quick,
            with_subdivision=refined,new_LPs_to_recheck=0))
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    table=out/'widen.csv'
    if save:
        f.write_bytes(gzip.compress(json.dumps(book,sort_keys=True).encode(),mtime=0))
        table.write_bytes(buf.getvalue().encode())
    else:assert table.read_bytes()==buf.getvalue().encode()
    print(buf.getvalue())
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--verify',action='store_true');g.add_argument('--run',action='store_true')
    g.add_argument('--extend',action='store_true',help='Add follow-up measurements to a completed first phase')
    ap.add_argument('--out',type=Path);args=ap.parse_args()
    if not args.verify and not args.out:ap.error('Supply --out.')
    path=args.out or D/'measured'
    if args.extend and (path/'extension.gz').exists():ap.error('Extension already exists.')
    audit(path,args.run)
    extension(path,not args.verify)
