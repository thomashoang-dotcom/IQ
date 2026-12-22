"""Compare the archived increasing-order expansion path with v14. Run audit.py for validity."""
from measure import b, base, here, np, steps, hashmask
from collections import Counter

def archived_prefix():
    obs, matrices=b.data()
    groups=Counter()
    for i,o in enumerate(obs[1:]):
        old=b.load(base/'results'/f'case_{i+1:02d}.gz')
        new=b.load(here/'measured'/f'case_{i:02d}.json.gz')
        assert old['case']==new['name']==o['case_id']
        ref=next(t for t in old['logs'] if t['arm']=='mixed')
        cur=new['results']['box_up']['path']
        assert ref['pivots'][:max(steps)]==cur['pivots']
        assert [p for p in ref['proofs'] if p['step']<=max(steps)]==cur['proofs']
        X=matrices[o['matrix']]
        R=b.load(base/'results'/('range_'+o['matrix'][:16]+'.gz'))
        out=b.classify(X,R['log'])[0]
        for p in cur['proofs']:
            pivot=X[p['pivot']]
            ceiling=np.array([float.fromhex(v) for v in p['limits']])
            idx=out & (X<=ceiling).all(axis=1)
            removed=X[idx]
            above=(removed>pivot).any(axis=1)
            below=(removed<pivot).any(axis=1)
            groups['at or below the pivot']+=int((~above).sum())
            groups['incomparable with pivot']+=int((above & below).sum())
            groups['strictly dominate pivot']+=int((above & ~below).sum())
            groups['all removals']+=len(removed)
            out[idx]=False
        assert hashmask(out)==cur['mask']
    print('v14 mixed pivots and accepted certificates match through the cap for all',len(obs)-1,'histories.')
    for k,v in groups.items():print(k,v)

if __name__=='__main__':
    archived_prefix()
