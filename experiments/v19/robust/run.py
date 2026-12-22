"""Check or regenerate the v19 close-comparison diagnostics."""
import argparse,csv,sys,json,subprocess
from pathlib import Path
from record import table,assess
from rational import rational_rows
HOME=Path(__file__).resolve().parent
REFERENCE=HOME/'measured'

def summary(out,write):
    from alternate_search import cases,ids
    profiles=json.loads((out/'alternates.json').read_bytes())
    eligible={k:r for (k,plan),r in cases.items() if plan=='observed'}
    assert len(eligible)==89 and len({r['history'] for r in eligible.values()})==75
    assert sum(int(r['targets']) for r in eligible.values())==420
    assert all(int(r['misses'])==0 for r in cases.values())
    constructed=[]
    for alt in profiles:
        k=alt['index'],alt['arm']
        truth='linear' if set(alt['powers'])=={1} else 'nonlinear'
        name=f"{alt['arm']}-{alt['index']}"
        row=assess('NYC23',name,truth,alt['history'],128,set(alt['true_targets']),
                   ids(eligible[k]),ids(cases[k,'protected']))
        row.update(selector=alt['arm'],seed=eligible[k]['seed'],first=alt['first'],
                   lost_favorite=int(alt['lost_favorite']))
        assert row['ordinary_missed']>0 and row['protected_missed']==0
        constructed.append(row)
    table(out/'adaptive_cases.csv',constructed,write)
    rows=[]
    def add(study,selector,eligible,alternatives):
        rows.append(dict(study=study,selector=selector,eligible=len(eligible),
            exhibits_loss=len(alternatives),histories=len({r['history'] for r in eligible}),
            loss_histories=len({r['history'] for r in alternatives}),
            targets=sum(int(r['targets']) for r in alternatives),
            ordinary_kept=sum(int(r['ordinary_kept']) for r in alternatives),
            protected_kept=sum(int(r['protected_kept']) for r in alternatives)))
    for method in ('all','entropy','reinforce','random'):
        E=[r for r in eligible.values() if method in ('all',r['arm'])]
        A=[r for r in constructed if method in ('all',r['selector'])]
        add('adaptive',method,E,A)
    with (out/'fixed_cases.csv').open() as f:
        fixed=[r for r in csv.DictReader(f) if r['buyer']=='constructed']
    assert len(fixed)==1
    add('fixed','reply_2',fixed,fixed)
    examples=rational_rows()
    table(out/'rational.csv',examples,write)
    for size in [3,1002]:
        alt=[dict(history=r['delta'],**r) for r in examples if r['rows']==size]
        add('rational',str(size)+'_rows',alt,alt)
    table(out/'summary.csv',rows,write)
    if out==REFERENCE:
        assert [(r['exhibits_loss'],r['eligible']) for r in rows[:4]]==[(49,89),(20,36),(9,24),(20,29)]
        assert rows[0]['loss_histories']==40
    print('Adaptive, fixed and rational checks passed.',flush=True)

def main():
    if not __debug__:raise RuntimeError('Use Python with assertions enabled.')
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run',action='store_true')
    group.add_argument('--verify',action='store_true')
    parser.add_argument('--out',type=Path)
    opts=parser.parse_args()
    out=opts.out.resolve() if opts.out is not None else REFERENCE
    if opts.run:
        if not opts.out or out==REFERENCE or REFERENCE in out.parents:
            parser.error("Supply a new output directory outside measured/.")
        if out.exists() and any(out.iterdir()):parser.error('Use an empty directory.')
        out.mkdir(parents=True,exist_ok=True)
    for name in ['adaptive.py','fixed.py']:
        subprocess.run([sys.executable,'-B',HOME/name,out,'run' if opts.run else 'verify'],check=True)
    summary(out,opts.run)

if __name__=='__main__':main()
