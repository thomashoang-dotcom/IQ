"""Audit 36 fixed final pools. Run after full generation or replay with assertions enabled."""
from pathlib import Path
import csv, json, subprocess, sys
from audit_unresolved import rows as followups
if not __debug__:raise SystemExit('Enable assertions')
here=Path(__file__).resolve().parent
extra=list(followups())
rows=[]
for i in range(36):
    root=here/f'case{i}'
    r=json.loads(subprocess.check_output([sys.executable,'-B',str(here/'witness_screen.py'),str(root)]))
    assert r['exhaustive']==r['minimax'] and r['minimax'][0]==r['minimax'][1]
    ps=list(csv.DictReader((root/'pairs.csv').open()))
    chosen=ps[r['chosen']]
    optimum=r['minimax'][0]
    assert int(chosen['upper'])==optimum
    cpu=json.loads((root/'cpu_ns.json').read_text())
    assert len(cpu)==65
    # A win requires strict improvement over a verified lower bound. A tie requires an upper bound.
    def win(k):
        a,b=r[k]
        assert a>=optimum and (a>optimum or b==optimum)
        return int(a>optimum)
    row=dict(case=i,phase='pilot' if i<6 else 'extension',
             seed=912001+i//2,truth=('linear','nonlinear')[i%2],prefix=r['prefixRows'],witnesses=r['profiles'],
             entropy_min=r['entropy'][0],entropy_max=r['entropy'][1],
             reinforce_min=r['reinforce'][0],reinforce_max=r['reinforce'][1],
             minimax=optimum,win_vs_entropy=win('entropy'),win_vs_reinforce=win('reinforce'),
             pair_A=chosen['i'],pair_B=chosen['j'],screened_pairs=32-r['checked'],checked_pairs=r['checked'],
             prefix_LPs=r['prefixLP'],screened_search_LPs=r['prunedLP'],exhaustive_LPs=r['allLP'],
             unresolved_child_rows=r['unresolved'],additional_posthoc_witnesses=sum(x[0]==i and x[3]!='unresolved' for x in extra),
             prefix_cpu_ns=cpu['prefix'],visited_solves_cpu_ns=sum(cpu[f'{k:02d}{s}'] for k in r['visited'] for s in 'ab'),
             all_child_solves_cpu_ns=sum(t for key,t in cpu.items() if key!='prefix'))
    rows.append(row)
w=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator='\n')
w.writeheader();w.writerows(rows)
for phase in ('pilot','extension','all'):
    for truth in ('linear','nonlinear','all'):
        zz=[z for z in rows if phase in (z['phase'],'all') and truth in (z['truth'],'all')]
        keys=['win_vs_entropy','win_vs_reinforce','checked_pairs','prefix_LPs','screened_search_LPs','exhaustive_LPs','unresolved_child_rows','additional_posthoc_witnesses']
        print(phase,truth,len(zz),{k:sum(z[k] for z in zz) for k in keys},file=sys.stderr)
