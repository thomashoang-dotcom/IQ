"""Replay the supplement with python -B verify.py /path/to/IQ-v18 trials."""
from compare import *
from statistics import median
import csv,collections
sys.path.insert(0,str(P))
import run as v
from io import StringIO
OUT=Path(sys.argv[2]).resolve()
assert OUT.is_dir()
manifest=hashlib.sha256(Path(__file__).with_name('compare.py').read_bytes()).hexdigest()
def save(name,rows):
    b=StringIO()
    w=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    target=OUT.parent/(OUT.name+'_'+name+'.csv')
    if target.exists():assert target.read_bytes()==b.getvalue().encode()
    else:target.write_bytes(b.getvalue().encode())
def run():
    ref=m.fingerprints()
    summaries=[];trials=[];allbuyers=[]
    for case in m.settings():
        city,tag,condition,n=case
        xx,H,prior,V,cx=v.prepare(city)
        truth=list(v.evaluate(city,H,xx))
        h=m.transcript(H[tag],condition)
        memo={}
        groups=collections.defaultdict(list)
        for filename,job in jobs(case):
            _,_,_,arm,i,pos=job
            r=m.v.check.load(OUT/filename)
            assert r['comparison_code']==manifest
            assert tuple(r[k] for k in ('city','tag','condition','arm','repetition','position'))==job
            raw=r['prune']
            assert len(raw['opposite'])==14
            assert 0<=raw['probe_seconds']<=r['screen']
            for k,proof in enumerate(raw['opposite']):
                if proof is not None:v.audit17.check_conflict(xx,e.flip(h,k),proof)
            live=[k for k,proof in enumerate(raw['opposite']) if proof is None] or [0]
            assert raw['live']==live
            full=m.ORIGINAL(h,arm)
            bs=[full[k] for k in live]
            probes=r['completed'][:14]
            assert len(probes)==14 and all(k=='conflict' and 0<=t<=r['screen'] for t,k,_ in probes)
            assert r['completed']==sorted(r['completed'],key=lambda a:a[0])
            # Standard IQ replay expects one consistency LP per remaining branch.
            # Audit the extra probes above and keep all 14 in total cost.
            normal=dict(r,completed=r['completed'][14:])
            stats,outer,seen=list(v.audit_trial(normal,bs,ref,xx,prior,V,cx,memo))[-1]
            assert stats['exact']==1 and outer==seen and stats['all_lp']+14==len(r['completed'])
            for reference in ('omit','omit_share'):
                original=m.v.check.load(P/'measured'/f'{tag}-{condition}-{reference}-0.gz')
                assert r['outer']==original['outer']==original['seen']
            head=dict(city=city,tag=tag,condition=condition,arm=arm,rep=i,position=pos)
            assessed=list(v.assess(head,outer,truth))
            assert assessed and all(t['full']==1 and t['turns']==15 for t in assessed)
            allbuyers.extend(assessed)
            row=dict(**head,probes=14,after_probes=len(bs),viable=len(bs)-stats['conflicts'],
              seconds=r['seconds'],probe_seconds=raw['probe_seconds'],row_lp=r['tests'],all_lp=len(r['completed']),
              ids=len(outer),id_digest=m.g.digest(r['outer']),max_kib=r['peak_kib'])
            trials.append(row);groups[arm].append(row)
        assert len({q['id_digest'] for group in groups.values() for q in group})==1
        a,b=groups['omit'],groups['omit_share']
        assert len(a)==len(b)==n
        for u in a,b:assert sum(r['position'] for r in u)==n//2
        def med(u,k):return median(r[k] for r in u)
        def fixed(k):
            x={r[k] for r in a+b}
            assert len(x)==1
            return x.pop()
        s=dict(city=city,tag=tag,condition=condition,pairs=n,after_probes=fixed('after_probes'),viable=fixed('viable'),
            separate_row=med(a,'row_lp'),transfer_row=med(b,'row_lp'),separate_total=med(a,'all_lp'),transfer_total=med(b,'all_lp'),
            separate_s=med(a,'seconds'),transfer_s=med(b,'seconds'),ids=fixed('ids'),speedup=med(a,'seconds')/med(b,'seconds'))
        print(s,flush=True)
        summaries.append(s)
    save('runs',trials);save('cases',allbuyers);save('summary',summaries)
    print(len(trials),'verified trials and',len(allbuyers),'buyer evaluations, including repeats.')
if __name__=='__main__':run()
