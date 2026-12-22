"""Recheck one frozen development history using the original v14 search.
Run: python -B review_check.py PATH_TO_UNPACKED_V14/nyc NEW_OUTPUT_FOLDER
No data changes. No GPU or model. Use assertions and the v14 requirements.
"""
import csv, sys, hashlib, os, json, platform, time, statistics, inspect
from pathlib import Path
from types import MethodType
if not __debug__: raise RuntimeError("Assertions are required")
root=Path(sys.argv[1]).resolve()
output=Path(sys.argv[2]).resolve()
output.mkdir(parents=True,exist_ok=False)
cpu=min(os.sched_getaffinity(0))
os.sched_setaffinity(0,{cpu})
sys.path.insert(0,str(root))
import search as s
from check import load,check_cut,range_mask,floor_power,witness
np=s.np
t0=time.perf_counter
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def writecsv(filename,rows):
    with (output/filename).open('w',newline='') as o:
        w=csv.DictWriter(o,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def record(filename,obj):
    (output/filename).write_text(json.dumps(obj,indent=2)+'\n')
tag='s84031'
X=s.loadfile('proof/catalog.json','da4abe889d28fd21571d347fb24f01a6242b0a384deccb2554fa1815ee2c8f90')['X']
h=s.loadfile('histories.json','91289f012a7a70558ccff653d522e2a06c9987d4ac83954041bdfcebeb34256a')[tag]
assert len(h)==14
s.simplex(np.eye(4))
meta=dict(source='IQ_v14_Experiments_and_Proofs.zip / nyc',files={p:sha(root/p) for p in ['search.py','check.py','proof/verify.py','histories.json','proof/catalog.json','results/range.json.gz','proof/nyc_rows.csv']},
          cpu=cpu,python=sys.version,numpy=np.__version__,scipy=s.scipy.__version__,platform=platform.platform(),tag=tag,
          clock='time.perf_counter, one pinned CPU, shared environment. Timed search includes immediate checks and updates. Excludes preparation, answer collection, stored ID comparison and second replay.')
begin=t0()
c=s.Catalog(X)
pretime=t0()-begin
meta['build_seconds']=pretime
meta['preprocessing']=c.fit_range()
prior=np.flatnonzero(c.pre).tolist()
assert prior==load(root/'results/range.json.gz')['pre']
V=[[tuple(floor_power(z,k,32) for k in (1,2,3)) for z in x] for x in X]
assert set(prior)==range_mask(load(root/'results/range.json.gz'),V,c.q)
meta['range_rows']=len(prior)
record('environment.json',meta)
natural=c.order.copy()
standard=c.proof_box
# Identical solver, checks, and mask scan. A dominance proof stops at x itself.
def no_expansion(self,x,rivals,pi,lam,wins,losses,extend):
    return standard(x,rivals,pi,lam,wins,losses,False)
plan=[('row','up'),('dominance','up'),('ceiling','up'),('dominance','down'),('ceiling','down')]
schedules=[plan,plan[::-1],plan[2:]+plan[:2]]
rows=[]
stored={}
for rep,schedule in enumerate(schedules,1):
    for pos,(arm,order) in enumerate(schedule,1):
        c.order=natural if order=='up' else natural[::-1]
        c.proof_box=MethodType(no_expansion,c) if arm=='dominance' else standard
        started=t0()
        stats,objects,kept,seen=s.run(c,h,tag,rep,arm!='row')
        elapsed=t0()-started
        final=stats[-1]
        sig=hashlib.sha256(json.dumps([objects,kept,seen],separators=(',',':')).encode()).hexdigest()
        if rep==1: stored[arm,order]=(objects,kept,seen,sig)
        assert stored[arm,order][-1]==sig
        r=dict(rep=rep,position=pos,arm=arm,mean_order=order,tests=final['tested'],successful_exclusions=final['proofs'],profiles=final['profiles'],kept=len(kept),witnessed=len(seen),unresolved=final['unresolved'],seconds=elapsed,proof_hash=sig)
        print(rep,arm,order,final['tested'],len(kept),len(seen),round(elapsed,3),flush=True)
        rows.append(r)
        writecsv('trials.csv',rows)
# Only after all timed work, compare IDs to exact classification and check proofs.
with open(root/'proof/nyc_rows.csv',newline='') as f:
    target={int(r['row_index']) for r in csv.DictReader(f) if r['classification']=='possible'}
summary=[]
for (arm,order),(objects,kept,seen,sig) in stored.items():
    live=np.array(prior)
    cert=set()
    at_pivot=weakly_below=strictly_above=incomp=0
    for kind,x,*payload in objects:
        assert x in live and x not in cert
        if kind=='witness':
            add=witness(payload[0],V,h)
            assert x in add
            cert.update(add)
            continue
        assert kind=='exclude'
        cut,pi,lam=payload
        assert sum(pi.values())>0 and all(type(m)==int and m>0 for m in pi.values())
        z=check_cut(X,h,cut,pi,lam)
        if arm!='ceiling':assert cut==[x]*4
        remove=(live==x) if arm=='row' else np.all(c.X[live]<=z,axis=1)
        assert x in live[remove]
        others=c.X[live[remove&(live!=x)]]
        below=np.all(others<=c.X[x],axis=1)
        above=np.all(others>=c.X[x],axis=1)&~below
        at_pivot+=1
        weakly_below+=int(below.sum())
        strictly_above+=int(above.sum())
        incomp+=int((~(below|above)).sum())
        live=live[~remove]
    assert len(prior)==len(live)+at_pivot+weakly_below+strictly_above+incomp
    assert list(live)==kept and sorted(cert)==seen and cert<=target<=set(kept)
    observations=[r for r in rows if (r['arm'],r['mean_order'])==(arm,order)]
    assert len(observations)==3 and len({r['tests'] for r in observations})==1
    results=dict(arm=arm,mean_order=order,tests=observations[0]['tests'],kept=len(kept),witnessed=len(seen),exact_ids=set(kept)==cert==target,median_seconds=statistics.median(r['seconds'] for r in observations),at_pivot=at_pivot,other_below_or_equal=weakly_below,other_above= strictly_above,other_incomparable=incomp)
    print(results,flush=True)
    summary.append(results)
writecsv('checked.csv',summary)
