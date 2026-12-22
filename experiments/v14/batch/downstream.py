"""Time a small, concrete downstream computation on all six 15k London histories.
Eight nearest *other* row distances per retained row. No omitted row is removed
from the neighbor index. Tied neighbor identities do not affect distances.
"""
from batch import *
from scipy.spatial import cKDTree,distance

def report(X, queries, index=None):
    positions=np.flatnonzero(queries)
    if index is not None:
        return index.query(X[positions],k=9,eps=0,workers=1)[0][:,1:]
    ans=np.empty((len(positions),8))
    for offset in range(0,len(positions),64):
        D=distance.cdist(X[positions[offset:offset+64]],X,metric='sqeuclidean')
        D.partition(8,axis=1)
        ans[offset:offset+len(D)]=np.sqrt(np.sort(D[:,:9],axis=1)[:,1:])
    return ans

def main(dest):
    obs,mats=data()
    study=[(i,c) for i,c in enumerate(obs) if c['n']==15000]
    assert len(study)==6 and all(c['city']=='London' for _,c in study)
    X=mats[study[0][1]['matrix']]
    R=np.arange(len(X))<64
    report(X,R)
    report(X,R,cKDTree(X))
    propose(X,R,study[0][1]['history'],'mixed',limit=4)
    results=[]
    trees={}
    for idx,(i,c) in enumerate(study):
        h=c['matrix'];X=mats[h]
        if h not in trees:
            s=ns();tree=cKDTree(X);trees[h]=(tree,(ns()-s)/1e6)
        tree,index_ms=trees[h]
        R,_,_=classify(X,load(dest/('range_'+h[:16]+'.gz'))['log'])
        for index_name in (['scan','index'] if idx%2==0 else ['index','scan']):
            index=tree if index_name=='index' else None
            answers={}
            arms=[0,12,64,128]
            offset=(idx+2*(index is not None))%4
            for arm in arms[offset:]+arms[:offset]:
                start=ns()
                if arm:
                    # An actual independently timed LP invocation. Reconstruct
                    # its mask by applying the verified coordinate ceilings.
                    obj=propose(X,R,c['history'],'mixed',limit=arm)
                    mask=R.copy()
                    for p in obj['proofs']:
                        limits=np.array([float.fromhex(x) for x in p['limits']])
                        mask&=~(X<=limits).all(axis=1)
                else:
                    mask=R.copy()
                mid=ns()
                distances=report(X,mask,index)
                stop=ns()
                if arm:
                    assert hashmask(mask)==obj['live'][arm]
                    assert np.array_equal(mask,v.replay(X,R,c['history'],obj['proofs']))
                assert np.all(np.isfinite(distances)) and np.all(np.diff(distances,axis=1)>=0)
                answers[index_name,arm]=(mask,distances)
                results.append(dict(case_id=c['case_id'],truth=c['truth'],seed=c['seed'],matrix=h,method=index_name,
                        pivots=arm,retained=int(mask.sum()),mask=hashmask(mask),index_construction_ms=index_ms if index is not None else '',
                        mask_ms=(mid-start)/1e6,query_ms=(stop-mid)/1e6,total_ms=(stop-start)/1e6,
                        distances_sha256=sha(distances.tobytes())))
            full=answers[index_name,0][1]
            for arm in arms[1:]:
                keep,dists=answers[index_name,arm]
                assert np.allclose(full[keep[R]],dists,rtol=1e-12,atol=1e-12)
            if index_name=='scan':scan=answers
            else:tree_results=answers
        for k in arms:
            assert np.array_equal(scan['scan',k][0],tree_results['index',k][0])
            assert np.allclose(scan['scan',k][1],tree_results['index',k][1],rtol=1e-12,atol=1e-12)
        print('Verified full reduction and scans/index for',c['case_id'],flush=True)
    write(dest/'downstream.csv',results)
    summary=[]
    for method in ['scan','index']:
      for arm in arms[1:]:
        apps=[r for r in results if r['method']==method]
        left=[r for r in apps if r['pivots']==0];right=[r for r in apps if r['pivots']==arm]
        assert [r['case_id'] for r in left]==[r['case_id'] for r in right]
        gains=[a['total_ms']-b['total_ms'] for a,b in zip(left,right)]
        summary.append(dict(method=method,pivots=arm,sessions=len(left),range_rows=sum(r['retained'] for r in left),filtered_rows=sum(r['retained'] for r in right),
            range_total_ms=sum(r['total_ms'] for r in left),filter_total_ms=sum(r['total_ms'] for r in right),filter_only_ms=sum(r['mask_ms'] for r in right),
            range_median_ms=statistics.median(r['total_ms'] for r in left),filter_median_ms=statistics.median(r['total_ms'] for r in right),
            improved=sum(g>0 for g in gains),median_paired_saving_ms=statistics.median(gains)))
    write(dest/'downstream_summary.csv',summary)
    print(summary,flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--cpu',type=int)
    args=p.parse_args()
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{args.cpu if args.cpu is not None else min(os.sched_getaffinity(0))})
    main(args.dest)
