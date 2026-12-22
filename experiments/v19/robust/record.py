"""Stable, human-readable tables. Never rewrite reference data during verification."""
import csv,io,json

def table(path,rows,write):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if write:
        with path.open('xb') as f:f.write(buf.getvalue().encode())
    else:assert path.read_bytes()==buf.getvalue().encode(),path

def assess(catalog,label,kind,history,rows,targets,ordinary,protected):
    assert targets<=protected
    assert ordinary<=protected
    out=dict(catalog=catalog,buyer=label,truth=kind,history=history,charged_turns=15,
             range_turns=1,comparisons=14,volunteered=0,targets=len(targets))
    for name,ids in [('ordinary',ordinary),('protected',protected)]:
        found=len(ids&targets)
        out.update({name+'_'+k:v for k,v in dict(rows=len(ids),fraction=len(ids)/rows,kept=found,
            missed=len(targets-ids),coverage=int(targets<=ids),recall=found/len(targets),
            precision=found/len(ids),missed_ids=' '.join(map(str,sorted(targets-ids)))).items()})
    return out
