"""Check downstream masks and summaries, then aggregate three timed runs.
Use after report.py has replayed the underlying integer exclusions.
"""
import argparse,csv,statistics
from pathlib import Path
from batch import write

def rows(p):
    with p.open() as f:return list(csv.DictReader(f))

def verify(root):
    lookup={(r['case_id'],int(r['budget'])):r for r in rows(root/'cases.csv')
            if r['arm']=='mixed' and r['budget_type']=='LP' and int(r['n'])==15000}
    for r in rows(root/'baselines.csv'):
        if r['method']=='verified_range' and int(r['n'])==15000:lookup[r['case_id'],0]=r
    data={}
    for rep,folder in enumerate((root,root/'replicate2',root/'replicate3'),1):
        table=rows(folder/'downstream.csv')
        assert len(table)==48
        keys={(r['case_id'],r['method'],int(r['pivots'])):r for r in table}
        assert len(keys)==48
        for (case,method,k),r in keys.items():
            target=lookup[case,k]
            assert all(target[c]==r[c] for c in ('seed','truth','retained','mask'))
            assert abs(float(r['mask_ms'])+float(r['query_ms'])-float(r['total_ms']))<1e-8
            assert len(r['distances_sha256'])==64
            data[rep,case,method,k]=r
            # Every repetition of one method must reproduce its first run.
            assert data[1,case,method,k]['distances_sha256']==r['distances_sha256']
        short=rows(folder/'downstream_summary.csv')
        assert len(short)==6
        for s in short:
            method=s['method']
            k=int(s['pivots'])
            caseids=sorted({r['case_id'] for r in table})
            assert len(caseids)==6==int(s['sessions'])
            costs=lambda j:[float(keys[i,method,j]['total_ms']) for i in caseids]
            delta=[a-b for a,b in zip(costs(0),costs(k))]
            for j,prefix in ((0,'range'),(k,'filter')):
                assert abs(float(s[prefix+'_total_ms'])-sum(costs(j)))<1e-8
                assert abs(float(s[prefix+'_median_ms'])-statistics.median(costs(j)))<1e-8
                key='range_rows' if j==0 else 'filtered_rows'
                assert sum(int(keys[i,method,j]['retained']) for i in caseids)==int(s[key])
            assert abs(float(s['median_paired_saving_ms'])-statistics.median(delta))<1e-8
            assert abs(float(s['filter_only_ms'])-sum(float(keys[i,method,k]['mask_ms']) for i in caseids))<1e-8
            assert int(s['improved'])==sum(x>0 for x in delta)
    aggregate=[]
    for method in ('scan','index'):
        for k in (0,12,64,128):
            def med(i,j):
                return statistics.median(float(data[z,i,method,j]['total_ms']) for z in (1,2,3))
            baseline=[med(i,0) for i in caseids]
            filt=[med(i,k) for i in caseids]
            d=[a-b for a,b in zip(baseline,filt)]
            totals=[sum(float(data[z,i,method,k]['total_ms']) for i in caseids) for z in (1,2,3)]
            aggregate.append(dict(method=method,pivots=k,sessions=6,repetitions=3,
                retained=sum(int(lookup[i,k]['retained']) for i in caseids),
                sum_of_session_medians_ms=sum(filt),faster_sessions=sum(x>0 for x in d),
                median_session_saving_ms=statistics.median(d),
                all_session_ms_1=totals[0],all_session_ms_2=totals[1],all_session_ms_3=totals[2]))
    return aggregate

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    agg=verify(args.dest)
    path=args.dest/'downstream_repeated.csv'
    if args.write:write(path,agg)
    else:assert rows(path)==[{k:str(v) for k,v in r.items()} for r in agg]
    print('Verified 144 measurements, all candidate mask references and recalculated downstream totals.')
