"""Read native reports, check the run identity and export scorebook views."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd

from .tables import build_score_tables
from .view import execution_context, render_scorebook


NATIVE_STEMS = ('case_status', 'heldout_learning', 'interaction_cases', 'interaction_summary',
                'paired_cases', 'paired_summary', 'recommendation_cases', 'recommendation_summary',
                'set_cases', 'set_summary', 'timing_cases', 'timing_summary')


def make_csv_snapshot(run_archive):
    """A deterministic, report-only ZIP, with case receipts left in the native archive."""
    from zipfile import ZipInfo
    from zipfile import ZIP_DEFLATED
    out = io.BytesIO()
    members = ['manifest.json','report/execution_summary.json', *[f'report/{s}.csv' for s in NATIVE_STEMS]]
    with ZipFile(run_archive) as raw, ZipFile(out,'w') as save:
        names=set(raw.namelist())
        for name in members:
            if name not in names and name.endswith('.csv'):
                continue
            item = ZipInfo(name)
            item.compress_type = ZIP_DEFLATED
            save.writestr(item, raw.read(name))
    return out.getvalue()


def _read_report(load):
    manifest = json.loads(load('manifest.json'))
    execution = json.loads(load('report/execution_summary.json'))
    run_id = manifest['run_id']
    if execution['run_id'] != run_id:
        raise ValueError('The report and manifest identify different runs')
    planned = set(manifest['planned_cases'])
    if execution['planned_cases'] != len(planned):
        raise ValueError('Planned case counts disagree')
    tables = {}
    for stem in NATIVE_STEMS:
        try:
            content = load(f'report/{stem}.csv')
        except (FileNotFoundError, KeyError):
            content = b''
        try:
            frame = pd.read_csv(io.BytesIO(content), dtype={'run_id':str,'case_id':str})
        except pd.errors.EmptyDataError:
            frame = pd.DataFrame()
        if 'run_id' in frame and not frame['run_id'].dropna().eq(run_id).all():
            raise ValueError(f'Foreign run ID in {stem}.csv')
        if 'case_id' in frame and not set(frame['case_id'].dropna()).issubset(planned):
            raise ValueError(f'Unknown case ID in {stem}.csv')
        tables[stem] = frame
    if 'case_id' in tables['case_status']:
        status = tables['case_status']
        if status.duplicated(['case_id','method']).any():
            raise ValueError('Duplicate case/method status records')
    return tables, manifest, execution


def native_report_input(input_path, base_dir):
    """Pass through a native run or select the unique scale run in a multi-run evidence ZIP."""
    path = Path(input_path).expanduser().resolve()
    if path.is_dir() or not path.exists():
        return path
    with ZipFile(path) as package:
        names = package.namelist()
        if 'manifest.json' in names:
            if not any(name.startswith('cases/') for name in names) and 'report/scorebook.html' in names:
                raise ValueError('This ZIP contains score tables only. Open its HTML directly or supply the full results ZIP to regenerate from the original decisions.')
            return path
        choices=[]
        for name in names:
            if not name.startswith('runs/') or not name.endswith('-results.zip'):
                continue
            data=package.read(name)
            with ZipFile(io.BytesIO(data)) as nested:
                if 'manifest.json' not in nested.namelist(): continue
                candidate=json.loads(nested.read('manifest.json'))
                run_id=str(candidate.get('run_id') or '')
                if not run_id or not name.endswith('-'+run_id+'-results.zip'):
                    raise ValueError('The nested result filename disagrees with its manifest identity.')
                cfg=candidate.get('config') or {}
                # Multi-run packages may contain the earlier pilot as a replication check.
                choices.append((name,run_id,str(cfg.get('preset') or ''),data))
        if len(choices)>1:
            choices=[c for c in choices if c[2] not in ('pilot','smoke')]
        if len(choices)!=1:
            raise ValueError('Supply one native results directory or ZIP. This evidence package has no unique primary run.')
        member,claimed_id,_,data=choices[0]
    dest = Path(base_dir) / 'native_archives' / (hashlib.sha256(data).hexdigest() + '.zip')
    if not dest.is_file() or hashlib.sha256(dest.read_bytes()).digest() != hashlib.sha256(data).digest():
        write_atomic(dest,data)
    print('Selected native results:',member,'| run:',claimed_id)
    return dest


def read_directory(run_dir):
    return _read_report(lambda name:(Path(run_dir)/name).read_bytes())


def read_snapshot(payload):
    with ZipFile(io.BytesIO(payload)) as z:
        return _read_report(z.read)


def write_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix='.write-', dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def make_scorebook(tables, manifest, execution, report_dir):
    report_dir = Path(report_dir)
    run_id = manifest['run_id']
    frames = build_score_tables(tables, manifest, execution)
    html = render_scorebook(tables, manifest, execution)
    if not isinstance(html,str) or not html.strip():
        raise ValueError('The scorebook renderer produced an empty document')
    for stem, frame in frames.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', stem) or not isinstance(frame,pd.DataFrame):
            raise ValueError('Invalid score table schema or filename')
        if 'run_id' in frame and not frame['run_id'].dropna().eq(run_id).all():
            raise ValueError(f'Derived table {stem} returned a different run ID')
    for stem, frame in frames.items():
        write_atomic(report_dir/'score_tables'/f'{stem}.csv',frame.to_csv(index=False).encode('utf-8'))
    write_atomic(report_dir/'scorebook.html',html.encode('utf-8'))
    return html


def score_mime(html, tables, manifest, execution):
    from html import escape
    run_id = str(manifest['run_id'])
    payload = base64.b64encode(html.encode('utf-8')).decode('ascii')
    # Preserve document styling and tables while keeping the saved notebook output readable without JavaScript.
    head = re.search(r'<head(?:\s[^>]*)?>(.*?)</head\s*>',html,re.I|re.S)
    body = re.search(r'<body(?:\s[^>]*)?>(.*?)</body\s*>',html,re.I|re.S)
    styles = ''.join(re.findall(r'<style(?:\s[^>]*)?>.*?</style\s*>',head.group(1),re.I|re.S)) if head else ''
    content = styles + body.group(1) if body else html
    action = (f'<p><a download="IQ_NYC_Scorebook_{escape(run_id,quote=True)}.html" '
              f'href="data:text/html;charset=utf-8;base64,{payload}">Download the standalone HTML scorebook</a></p>')
    context=execution_context(manifest,execution)
    text = (f'NYC property sales. Run {run_id}. Catalog sizes: {manifest["config"]["sizes"]}. '
            f'{execution["recorded_method_results"]} of {execution["planned_method_results"]} planned method results recorded. '
            f'Timing scope: {context["clock_scope"]}. Use the HTML view for per-method, paired and IOD outer-set scores.')
    summary = build_score_tables(tables, manifest, execution)['scores_by_setting_method']
    methods = ('IQ', 'AMPLe', 'EA', 'AA')
    lines = [text, '', 'Mean Top-10 recall by catalog size and utility family', '',
             '| Parcels | Family | IQ | AMPLe | EA | AA |', '|---:|---|---:|---:|---:|---:|']
    for (n, family), group in summary.groupby(['n','family'],sort=False):
        values = dict(zip(group['method'],group['mean_top10_recall']))
        cells = [f'{100 * values[m]:.1f}%' if pd.notna(values.get(m)) else '—' for m in methods]
        lines.append('| ' + ' | '.join([str(n),str(family),*cells]) + ' |')
    if not summary.empty and "mean_certified_outer_returned" in summary:
        lines += ['', 'IOD certified outer-set outputs', '',
                  '| Parcels | Family | Covered / scored | Mean returned | Precision | Recall |', '|---:|---|---:|---:|---:|---:|']
        for _,row in summary[summary['method'].eq('IOD')].iterrows():
            valid=int(row['certified_outer_outputs'])
            covered=str(int(row['certified_outer_fully_covered'])) if pd.notna(row['certified_outer_fully_covered']) else '—'
            returned=f'{row["mean_certified_outer_returned"]:.1f}' if pd.notna(row["mean_certified_outer_returned"]) else '—'
            rates=[f'{100*row[k]:.2f}%' if pd.notna(row[k]) else '—' for k in ['mean_certified_outer_precision','mean_certified_outer_recall']]
            lines.append('| '+' | '.join([str(row['n']),str(row['family']),f'{covered}/{valid}',returned,*rates])+' |')
    fallback = '\n'.join(lines)
    return {'text/html':content + action,'text/markdown':fallback,'text/plain':fallback}
