"""Discover and independently verify all-row witnesses on the stored L4 histories.
Use --small for the 5000-by-500 preflight. A full replay uses up to 2 GB RAM.
"""
from skip import DATA, clock, sha256, Path, require, environment, write_csv, median
from generate import _generation_plan, _blocks
import argparse, csv, json, numpy as np

def input_matrix(m, cache):
    n,d=m['n'],m['d']
    if cache is not None:
        X=np.load(cache/(m['case']+'.npy'),mmap_mode='r',allow_pickle=False)
    else:
        X=np.empty((n,d),dtype='<f8')
        plan,_,_=_generation_plan(n,d,m['catalog_seed'],'mixed')
        for i,z in _blocks(plan,n,d,64):
            X[i:i+len(z)]=z
    require(X.shape==(n,d) and X.dtype==np.dtype('<f8') and X.flags.c_contiguous,'shape')
    require(sha256(memoryview(X).cast('B')).hexdigest()==m['numeric_sha256'],'matrix hash')
    return X

def find(X,m):
    """Project sequentially onto the violated comparison and spread halfspaces.

    Numerical tolerances are heuristic margins. Only certify() decides acceptance.
    Always try the unit power first. If the numerical search has not found a
    candidate after 64 passes, try one half for all unspecified columns.
    """
    n,d=X.shape
    for default in [2,1]:
        p=np.full(d,default)
        for j,curve in m['curvature']:
            p[j]=1 if curve=='concave' else 3
        Z=np.array(X,copy=True)
        for off in range(0,n,128):
            A=Z[off:off+128]
            if default==1:
                np.sqrt(A,out=A)
                A[:,p==3]*=X[off:off+128,p==3]
            else:
                A[:,p==1]=np.sqrt(A[:,p==1])
                A[:,p==3]**=1.5
        H=np.vstack([Z[i]-Z[j] for i,j in m['wins']]+[np.zeros(d) for _ in m['orders']])
        for row,(i,j) in zip(H[len(m['wins']):],m['orders']):
            row[i]=1
            row[j]=-1
        row_sq=(H*H).sum(1)
        if row_sq.min()<=0: continue
        w=np.ones(d)/d
        for k in range(64):
            for _ in range(10):
                if (H@w).min()>1e-5: break
                for l,row in enumerate(H):
                    margin=row@w
                    if margin<1e-4:
                        w+=row*((1e-4-margin)/row_sq[l])
                np.maximum(w,0,out=w)
                if w.sum()==0: return None
                w/=w.sum()
            U=Z@w
            gap=1.05*U.min()-U.max()
            if gap>1e-5 and (H@w).min()>1e-5:
                return dict(default_twice=default,passes=(2-default)*64+k+1,
                            twice_power=p.tolist(),mass=np.rint(w*10**12).astype(np.int64).tolist())
            if gap<=1e-5:
                v=1.05*Z[U.argmin()]-Z[U.argmax()]
                if v@v<=0:break
                w+=v*((.001-gap)/(v@v))
            np.maximum(w,0,out=w)
            if w.sum()==0: return None
            w/=w.sum()
        del Z, A
    return None

def certify(X,m,obj):
    """Check a fresh proposal against all observable facts using integer intervals."""
    require(obj is not None,'unknown')
    n,d=X.shape
    require(m['range']==[.5,1.5] and not m['ties'] and len(m['transcript'])==14,'budget')
    pairs=[]
    for t in m['transcript']:
        i,j,s=t['i'],t['j'],t['answer']
        require(0<=i<n and 0<=j<n and s in (1,-1),'pair')
        pairs.append([i,j] if s==1 else [j,i])
    require(pairs==m['wins'] and len(m['orders'])==2 and len(m['curvature']) in (2,3),'input')
    v,p=obj['mass'],obj['twice_power']
    Q=1<<22
    require(len(v)==len(p)==d and all(type(c)==int and c>=0 for c in v) and all(type(r)==int and r in (1,2,3) for r in p),'profile')
    mass=sum(v)
    require(0<mass and (Q+4)*mass<2**63,'mass bound')
    require(all(p[j]=={'convex':3,'concave':1}[direction] for j,direction in m['curvature']),'powers')
    order=min(v[i]-v[j] for i,j in m['orders'])
    require(order>0,'mass order')
    w=np.asarray(v,dtype=np.int64)
    nonunit=np.flatnonzero(np.array(p)!=2)
    cube=np.array(p)[nonunit]==3
    lo=[]; hi=[]
    for off in range(0,n,128):
        x=X[off:off+128]
        require(np.all((x>=0)&(x<=1)),'domain')
        a=(x*Q).astype(np.int64)
        b=a+1
        z=(x[:,nonunit]*(Q*Q)).astype(np.int64)
        root=np.sqrt(z).astype(np.int64)
        require(np.all((root**2<=z)&(z<(root+1)**2)),'square root')
        lower=root.copy()
        upper=root+1
        idx=nonunit[cube]
        lower[:,cube]=(a[:,idx]*root[:,cube])//Q
        upper[:,cube]=(b[:,idx]*(root[:,cube]+1)+Q-1)//Q
        a[:,nonunit]=lower
        b[:,nonunit]=upper
        require(np.all((a>=0)&(a<=b)&(b<=Q+4)),'enclosure')
        lo.extend((a@w).tolist())
        hi.extend((b@w).tolist())
    gap=min(lo[i]-hi[j] for i,j in pairs)
    margin=21*min(lo)-20*max(hi)
    require(gap>0 and margin>0,'inconclusive proof')
    return dict(witnessed=n,order_numerator=order,choice_numerator=gap,mass=mass,
                choice_denominator=Q*mass,target_numerator=margin,target_denominator=20*Q*mass)

def run(folder,cache,repeats,small):
    folder.mkdir(parents=True,exist_ok=True)
    with (DATA/'l4_operator.csv').open() as src:
        configs=list(csv.DictReader(src))
    if small: configs=configs[:1]
    trials=[];summary=[];profiles={}
    for r in configs:
        case=r['case_id']
        m=json.loads((DATA/'l4'/(case+'.json')).read_text())
        require(m['case']==case and m['numeric_sha256']==r['numeric_sha256'],'source')
        X=input_matrix(m,cache)
        require(int(r['retained'])==len(X) and int(r['charged'])==15,'archive')
        for trial in range(repeats+1):
            t0=clock()
            obj=find(X,m)
            t1=clock()
            proof=certify(X,m,obj)
            mask=np.ones(len(X),dtype=np.bool_)
            t2=clock()
            if trial==0: continue
            if case in profiles: require(profiles[case]==obj,'proposal changed')
            profiles[case]=obj
            trials.append(dict(case=case,n=len(X),d=X.shape[1],trial=trial,passes=obj['passes'],default_power=obj['default_twice']/2,
                               search_s=(t1-t0)/1e9,verify_s=(t2-t1)/1e9,total_s=(t2-t0)/1e9,**proof))
        rows=trials[-repeats:]
        summary.append(dict(case=case,n=len(X),d=X.shape[1],family=r['generator'],repetitions=repeats,witnessed=proof['witnessed'],
                       turns=15,volunteered=len(m['orders'])+len(m['curvature']),passes=obj['passes'],default_power=obj['default_twice']/2,
                       **{field:median(z[field] for z in rows) for field in ['search_s','verify_s','total_s']}))
        print(summary[-1],flush=True)
        del X
    write_csv(folder/'large_trials.csv',trials)
    write_csv(folder/'large_medians.csv',summary)
    (folder/'large_profiles.json').write_text(json.dumps(profiles,separators=(',',':'))+'\n')
    info=environment()
    info.update(source=sha256(Path(__file__).read_bytes()).hexdigest(),cache=bool(cache),cases=len(summary),repetitions=repeats,
                median_s=median(r['total_s'] for r in summary))
    (folder/'large_system.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('new_large'))
    p.add_argument('--cached-matrices',type=Path)
    p.add_argument('--small',action='store_true')
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    require(args.repeats>=1,'invalid repeats')
    run(args.output,args.cached_matrices,args.repeats,args.small)
