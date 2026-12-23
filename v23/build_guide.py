"""Generate a static reviewer guide with local links. Run after archived/verify.py."""
from pathlib import Path
import csv, sys
from html import escape
from statistics import fmean

root = Path(__file__).resolve().parent
source = root/'archived'/'data' if (root/'archived'/'data').exists() else root.parent/'cross23'/'data'
if len(sys.argv) > 1:
    source = Path(sys.argv[1])
target = Path(sys.argv[2]) if len(sys.argv)>2 else root/'comparisons.html'
def read(name):
    with (source/(name+'.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))
def sel(rows,**kwargs):
    return [r for r in rows if all(r[k]==v for k,v in kwargs.items())]
def yes(rows,k):
    return sum(r[k]=='True' for r in rows)
def avg(rows,k):
    return fmean(float(r[k]) for r in rows)
def limits(rows,k):
    vals=[int(float(r[k])) for r in rows if r[k]]
    return '–'.join(dict.fromkeys([str(min(vals)),str(max(vals))]))
def pair(rows,key,fmt='.1%'):
    return ' / '.join(format(avg(rows,k+'_'+key),fmt)for k in ['iq','ref'])
def tri(rows):
    gaps=[float(i['iq_alpha'])-float(i['ref_alpha'])for i in rows]
    return ' / '.join(map(str,[sum(d< -1e-12 for d in gaps),sum(abs(d)<=1e-12 for d in gaps),sum(d>1e-12 for d in gaps)])) if gaps else '—'
html=['''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>IQ · Archived comparisons</title>
<style>
:root{--ink:#192e41;--teal:#00695c;--line:#d1dddf;--muted:#485f70}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f5f8f8;font:16px/1.53 system-ui,-apple-system,sans-serif}
main,header>div,nav{max-width:1120px;margin:auto;padding:0 22px}
header{background:#122d40;color:#fff;padding:34px 0 30px;border-top:5px solid #36c2aa}
header p,footer p{margin:5px 0}header p{color:#deecf1}
h1,h2,h3{line-height:1.2;letter-spacing:-.025em}h1{font-size:clamp(30px,4vw,44px);margin:7px 0}
small,.tag{font-size:12px;letter-spacing:.11em;text-transform:uppercase;font-weight:750;color:var(--teal)}small{color:#8de0ce}
nav,.sources{display:flex;gap:8px 18px;flex-wrap:wrap;font-size:14px}nav{padding-top:16px;padding-bottom:16px;font-weight:650}
a{color:#075e62;text-decoration-thickness:1px;text-underline-offset:3px}a:hover,a:focus{color:#002b46}
section{background:white;padding:24px 28px;margin-bottom:20px;border:1px solid var(--line);border-radius:8px;scroll-margin-top:12px}
h2{font-size:25px;margin:6px 0 10px}h3{font-size:18px;margin:22px 0 7px}
p{max-width:97ch;margin:8px 0 13px}.muted,footer,.sources{color:var(--muted);font-size:14px}.sources{align-items:center;margin-top:16px}
.wrap{overflow-x:auto;margin:13px 0}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;line-height:1.3}
th,td{padding:9px 10px;text-align:right;border-bottom:1px solid #e1e9e9;white-space:nowrap}
th:first-child,td:first-child{text-align:left}thead th{background:#e6f2ef;color:#144e4d;font-size:13px}
tbody th{text-align:left;font-weight:600}tbody tr:nth-child(even){background:#f7fafa}tbody tr:hover{background:#f0f5e0}
.intro{border-left:4px solid var(--teal);padding:2px 16px;margin:2px 0 22px;font-size:15px}
footer{padding:6px 0 32px}code{font-size:.9em}section:target{border-color:#68a6a2}
@media(max-width:680px){main,header>div,nav{padding-left:12px;padding-right:12px}section{padding:16px 12px}h2{font-size:22px}td,th{padding:8px}}
@media print{@page{size:A4 landscape;margin:12mm}nav,.sources{display:none}body,header,section{background:#fff;color:#122d40}header p,small{color:#122d40}header{padding:8px 0}section{break-inside:avoid;border:none;padding:10px 0}th,td{padding:5px 7px}table,thead th{font-size:10pt}.wrap{overflow:visible}p{font-size:11pt}}
</style></head>
<body><header id="top"><div><small>IQ &nbsp; / &nbsp; Reviewer artifact guide</small>
<h1>Archived comparisons</h1>
<p>This guide accompanies the manuscript and documents five earlier experiments with simulated buyers.</p></div></header>
<nav aria-label="Experiments"><a href="#grid">01 · IOD</a><a href="#icde">02 · EA and AA</a><a href="#serial">03 · AMPLe</a><a href="#nyc">04 · NYC</a><a href="#cuts">05 · Preference cuts</a><a href="#language">06 · Qwen</a></nav>
<main><div class="intro"><p><b>A hit</b> means one recommended row has relative regret at most 1/21. <b>Coverage</b> means the returned set contains every target, where 1.05 times the row’s utility reaches the best utility. One hit can leave many targets missing.</p>
<p>IQ spends one reply on the power range and up to fourteen on comparisons. Counts describe archived cases. Repeated buyers, nested catalogs and prefixes share information. Timers belong to their own execution environments.</p></div>''']
add=html.append
def section(anchor,tag,title,body):
    add(f'<section id="{anchor}"><div class="tag">{tag}</div><h2>{title}</h2><p>{body}</p>')
def note(s):
    add('<p class="muted">'+s+'</p>')
def table(title,headers,rows):
    add('<div class="wrap" role="region" tabindex="0" aria-label="'+escape(title)+'"><table aria-label="'+escape(title)+'"><thead><tr>')
    add(''.join('<th scope="col">'+escape(h)+'</th>' for h in headers.split('|'))+'</tr></thead><tbody>')
    for r in rows:
        assert len(r)==len(headers.split('|'))
        add('<tr><th scope="row">'+escape(str(r[0]))+'</th>'+''.join('<td>'+escape(str(v))+'</td>'for v in r[1:])+'</tr>')
    add('</tbody></table></div>')
def end(*files):
    add('<div class="sources">Source tables '+''.join('<a href="archived/data/'+f+'">'+f+'</a>' for f in files)+'<a href="#top">Back to top ↑</a></div></section>')

section('grid','01 · Original L4 grid and separate T4 repeat','IQ retained every row on the high-dimensional grid',
'Each device covered nine nonlinear cases with 5,000–15,000 rows and 500–5,000 attributes. IQ received four or five volunteered judgments and used 15 charged turns. Each IQ trajectory appears against four separately executed budgets of the off-grid IOD extension.')
g=read('grid_iq')
d=read('grid_iod')
result=[]
for tag,label in [('L4','L4'),('ICDE','T4')]:
    q={r['source_new_run_id']:r for r in sel(g,source=tag)}
    for k in ['0','5','15','30']:
        a=sel(d,source=tag,iod_adaptive_budget=k)
        done=sel(a,completed='True')
        wins=sum(float(q[r['source_new_run_id']]['system_run_seconds'])<float(r['system_run_seconds']) for r in done)
        result.append([label,k,limits(a,'adaptive_questions'),len(done),len(a)-len(done),f'{wins} / {len(done)}' if done else '—'])
table('IOD adaptive budgets','Device|Requested|Answered|Completed|Time-limited|IQ faster / completed',result)
note('IOD initialization required 502, 1,002 or 5,002 replies in addition to its adaptive answers. The L4 outer sets covered all targets. IQ’s empirical shortlist missed 586 targets in six of nine cases. The final L4 export reused saved timings.')
end('grid_iq.csv','grid_iod.csv')

section('icde','02 · T4 single-item recommendations','Recommendation accuracy depends on the protocol',
'The linear tests used neutral openings. The nonlinear stress tests supplied IQ with volunteered evidence and projected the linear methods onto four grouped features. EA and AA selected from bounded candidates. Regret uses the full original catalog.')
items=read('icde_items')
result=[]
for tr in ('linear','nonlinear'):
    for method in ('IQ','AA','EA'):
        for dim in (['4','20'] if method=='EA' and tr=='linear' else [None]):
            prefix=('New system' if tr=='linear' else 'v4') if method=='IQ' else 'ISRL '+method
            a=[r for r in items if r['truth']==tr and r['method'].startswith(prefix) and (dim is None or r['n_attributes']==dim)]
            b=[r for r in a if r['regret']]
            result.append([tr.title(),method+({'4':' · 4D','20':' · 20D → 4D'}.get(dim,'')),len(a),len(b),yes(b,'hit'),limits(b,'charged_turns'),format(avg(b,'regret'),'.3%')])
table('Recommendation outcomes','Truth|Method|Planned|Returned|Hits|Replies|Mean regret',result)
note('The 5,000-row 4D EA training run produced no recommendation. Its regret is unavailable. Mean regret and reply ranges use returned recommendations. The Top-10 records are ranking adapters.')
end('icde_items.csv','icde_sets.csv')

section('serial','03 · Original serial CPU study','IQ and the AMPLe catalog adapter',
'The 153 cases reuse 33 profiles across inputs and catalog sizes. IQ and AMPLe share catalog observations and a simulated buyer. Each paired cell lists <b>IQ / AMPLe</b>. The two AMPLe checkpoints use the same trajectory.')
s=read('serial_pairs')
result=[]
for out,name in [('point_epsilon_set','Point'),('top10','Top 10'),('empirical_ensemble','Empirical')]:
    for view,label in [('equal_turns','15 turns'),('equal_pairs','14 pairs')]:
        a=sel(s,iq_output=out,view=view)
        result.append([name,label,f"{yes(a,'iq_coverage_valid')} / {yes(a,'ref_coverage_valid')}",yes(a,'joint'),pair(a,'precision'),pair(a,'recall'),pair(a,'returned_fraction'),pair(a,'online_seconds','.2f')])
table('Output quality across 153 cases','Output|Matched on|Covered|Both|Precision|Recall|Returned|Warm s',result)
note('Returned is mean catalog fraction. Top 10 can cover every target only if at most ten qualify. Warm times include IQ’s original neutral opening and exclude generated summaries. At 15 turns IQ took longer on every point-set pair.')
add('<h3>Point sets at equal charged turns</h3>')
note('Joint α uses only pairs where both methods covered all targets. It measures the largest positive additive shortfall among returned rows. A dash means no comparable pair. Lower, tied and higher refer to IQ relative to AMPLe, using the original values and absolute tolerance 10⁻¹².')
serial=sel(s,iq_output='point_epsilon_set',view='equal_turns')
def groups(a):
    for city in ['London','Dallas','Denver','Controlled','500D','Concave']:
        for tr in ['linear','nonlinear']:
            b=sel(a,city=city,truth=tr)
            if b:yield city,tr,b
result=[]
for city,tr,a in groups(serial):
    j=sel(a,joint='True')
    result.append([city,tr,len(a),len(j),tri(j),pair(j,'alpha','.4f') if j else '—',pair(a,'missed_targets','.1f'),pair(a,'returned',',.1f')])
table('Fitted point sets and paired alpha','Catalog|Truth|Eligible|Joint|Lower / tie / higher|Mean joint α|Mean misses|Mean rows',result)
note('Misses and returned sizes use all eligible cases in the row. The first three catalogs contain real listings. Controlled, 500D and Concave are synthetic. The original conditional outer set covered all 99 eligible cases and was smaller than the unlearned range envelope in 93. Imputed amenities excluded 54 cases from certification.')
end('serial_pairs.csv')

section('nyc','04 · Full NYC catalog on a shared host','One favorite, different target sets',
'All four recommendation methods chose the optimal row at index 1157 for each buyer. EA’s linear regret test stopped before any replies. AA used 11–15 replies. Off-grid IOD returned an outer set after six initial and nine adaptive replies. All five methods used the same 17,167-row catalog.')
ny=sel(read('nyc_sets'),checkpoint='final')
result=[]
for key in sorted({r['case_id'] for r in ny}):
    a=sel(ny,case_id=key)
    def one(m,o):
        return sel(a,method=m,output=o)[0]
    q=one('IQ','point_set')
    ref=one('AMPLe','point_set')
    result.append([q['seed'],q['family'],q['target_count'],q['false_negatives']+' / '+ref['false_negatives'],q['returned']+' / '+ref['returned'],format(int(one('IQ','certified_outer')['returned']),','),format(int(one('IOD','certified_outer')['returned']),',')])
table('NYC fitted and protected outcomes','Profile|Truth|Targets|Point misses¹|Point rows¹|IQ outer|IOD outer',result)
note('¹ Point cells show IQ / AMPLe at 15 charged turns. The outer columns are original bounded computations. The manuscript’s later exact search uses additional verification. No concurrent pair qualified for matched timing.')
end('nyc_interviews.csv','nyc_sets.csv','nyc_pairs.csv')

section('cuts','05 · Separate CPU study · A and B','What did the preference inequalities remove?',
'On 91 of 99 eligible serial cases, IQ retained fewer rows with preference inequalities. The control kept the fitted guide and candidate mask from the same history. The table compares <b>IQ / cuts removed</b> at 15 turns. Both arms covered all targets.')
result=[]
for city,tr,a in groups(read('cuts_15')):
    r,=a
    result.append([city,tr,r['eligible'],r['joint'],' / '.join(r[k] for k in ['iq_lower','tied','iq_higher']),pair(a,'alpha','.4f'),pair(a,'returned',',.1f')])
table('Paired inequality ablation','Catalog|Truth|Eligible|Joint|Lower / tie / higher|Mean joint α|Mean rows',result)
note('Each order compares IQ to the control at tolerance 10⁻¹². In all six 500D cases both returned all 128 rows. The larger archive also records prefixes and shared-power and linear ablations for the 153 serial cases, six NYC cases and 90 additional stress cases.')
end('cuts_15.csv','abc_pairs.csv.gz')

section('language','06 · Separate CPU study · C','Two fixed neutral messages accounted for the bypass',
'Both paths used the same warm CPU server with alternating order. An exact text match skipped the opening model call. Every serial transcript, score vector, point set, empirical union and all 99 eligible outer sets matched. Both paths generated summaries.')
live=read('abc_language')
result=[]
for protocol,opening,name in [('serial','neutral','Serial neutral'),('nyc','neutral','NYC neutral'),('serial','volunteered','Volunteered')]:
    a=sel(live,protocol=protocol,opening=opening)
    for key,label in [('qwen','Qwen opening'),('bypass','Exact-match rule')]:
        result.append([name,label,len(a),sum(int(r[key+'_opening_calls'])for r in a),*[format(avg(a,key+'_'+field),'.2f') for field in ['seconds','summary_s','native_s']]])
table('Warm CPU model timing','Group|Path|Cases|Opening calls|Point s|Summary s|Full s',result)
note('Times are means in seconds. Full time includes empirical output, eligible verification and the summary. Both paths processed the volunteered opening and applied two weight orders and two curvature statements. This check does not establish performance on independent prose.')
end('abc_language.csv')
add('''<footer><b>Recheck the measurements</b><p>Run <code>python3 archived/verify.py</code> from the unpacked companion directory. The script uses the bundled tables without network access.</p><div class="sources"><a href="archived/README.md">Protocol notes</a><a href="archived/sources.json">Input hashes</a><a href="archived/data/columns.csv">Source fields</a></div></footer></main></body></html>''')
target.write_text('\n'.join(html),encoding='utf-8')
