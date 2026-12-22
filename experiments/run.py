"""IQ v20 experiments and verification. Run with Python -B and assertions enabled.

Use --output PATH for an empty or previously interrupted job. Keep the same
runtime and release to resume. Choose a different path to repeat measurements.
"""
import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
OLD = ROOT / 'v14'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for b in iter(lambda: src.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def files(folder):
    paths = [folder] if folder.is_file() else folder.rglob('*')
    return {p.relative_to(folder.parent).as_posix(): sha(p)
            for p in sorted(paths) if p.is_file()}


def read_json(f):
    return json.loads(f.read_bytes())


def read_csv(f):
    with f.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def save(f, obj):
    tmp = f.with_name('.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('x', encoding='utf-8') as out:
        json.dump(obj, out, sort_keys=True, indent=2, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    if f.exists():
        raise FileExistsError(f)
    tmp.rename(f)


def check_release():
    manifest = ROOT / 'SHA256SUMS'
    seen = set()
    for line in manifest.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        m = re.fullmatch(r'([a-fA-F0-9]{64})\s+[*]?(.+)', line)
        if not m:
            raise ValueError('Malformed checksum record')
        rel = PurePosixPath(m[2])
        p = ROOT / rel
        if (not rel.parts or rel.is_absolute() or '..' in rel.parts or '\\' in m[2]
                or p in seen or p.is_symlink() or not p.resolve().is_relative_to(ROOT)
                or sha(p) != m[1].lower()):
            raise ValueError(f'Source integrity check failed for {rel}')
        seen.add(p)
    if ROOT / 'run.py' not in seen:
        raise ValueError('Missing runner checksum')
    print('Verified release files', len(seen), flush=True)
    return sha(manifest)


def preflight():
    nyc = OLD / 'nyc'
    catalog = read_json(nyc / 'proof/catalog.json')
    histories = read_json(nyc / 'histories.json')
    assert len(catalog['X']) == 17167 and histories['s84031'] == catalog['history']
    for h in histories.values():
        assert len(h) == 14 and len({tuple(sorted((i, j))) for i, j, _ in h}) == 14
        assert all(i != j and 0 <= i < 17167 and 0 <= j < 17167 and a in (-1, 1) for i, j, a in h)
    rows = read_csv(nyc / 'proof/nyc_rows.csv')
    assert [int(r['row_index']) for r in rows] == list(range(17167))
    expected = {int(r['row_index']) for r in rows if r['classification'] == 'possible'}
    assert len(expected) == 690 and expected <= set(catalog['outer'])
    assert len(read_json(OLD / 'acquisition/fixtures/manifest.json')['cases']) == 24
    print('Input dimensions, histories, answer signs and row IDs checked.', flush=True)
    return expected


def identity(mode, release):
    packages = {name: importlib.metadata.version(name) for name in
                ('numpy', 'scipy', 'threadpoolctl', 'matplotlib')}
    cpu = next((r.split(':', 1)[1].strip() for r in Path('/proc/cpuinfo').read_text().splitlines()
                if r.startswith('model name')), platform.processor())
    return dict(mode=mode, sha256sums=release, python=sys.version, python_packages=packages,
                system=platform.platform(), cpu=cpu, affinity=sorted(os.sched_getaffinity(0)),
                numerical_threads=1, workers='study-specific', device='CPU', model='frozen, where applicable')


class Job:
    def __init__(self, root, ident):
        self.root = root
        self.stamps = root / '_checks'
        self.logs = root / '_logs'
        self.env = os.environ.copy()
        self.env.pop('PYTHONOPTIMIZE', None)
        self.env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', MPLBACKEND='Agg')
        for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                  'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            self.env[k] = '1'
        ident_path = root / 'runtime.json'
        if ident_path.is_file():
            if read_json(ident_path) != ident:
                raise RuntimeError('Runtime or release differs. Choose an unused output directory.')
        else:
            if any(f.name != '.lock' for f in root.iterdir()):
                raise RuntimeError('Nonempty directory with no known job identity. Choose an unused output directory.')
            save(ident_path, ident)
        self.logs.mkdir(exist_ok=True)
        self.stamps.mkdir(exist_ok=True)
        self.stages = []

    def stage(self, name, study, commands, *, resume=False, copy=False, fixture=False, check=None):
        """Give each stage independent outputs, a private log and a checked commit."""
        out = self.root / name
        marker = self.stamps / (name + '.json')
        self.stages.append(name)
        if marker.exists():
            record = read_json(marker)
            if (record['commands'] != commands or record['files'] != files(out)
                    or record['log_sha256'] != sha(self.logs / record['log'])):
                raise RuntimeError(f'Changed stage {name}. Inspect the job and choose a new output directory.')
            print('Reused checked stage', name, flush=True)
            return out
        if out.exists() and not resume:
            # Keep incomplete work and its original log outside the active output tree.
            backup = self.root.parent / (self.root.name + '-interrupted-' + name + '-' + uuid.uuid4().hex[:12])
            out.rename(backup)
            print('Preserved interrupted files at', backup, flush=True)
        if copy:
            shutil.copytree(ROOT / study / 'measured', out)
        replacements = {'@out': out, '@transfer': self.root / 'transfer',
                        '@nycorders': self.root / 'nycorders',
                        '@results': out / 'results', '@finish': out / 'finish', '@metrics': out / 'metrics'}
        log = self.logs / (name + '-' + uuid.uuid4().hex[:12] + '.log')
        start = time.monotonic()
        with log.open('x', encoding='utf-8', buffering=1) as stream:
            for command in commands:
                args = [str(replacements.get(token, token)) for token in command.split()]
                print('Running', study, '/', command, flush=True)
                print('$', command, file=stream)
                proc = subprocess.Popen([sys.executable, '-B', '-u', *args], cwd=ROOT / study,
                                        env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, errors='replace')
                try:
                    tick = time.monotonic()
                    for line in proc.stdout:
                        stream.write(line)
                        if time.monotonic() - tick >= 25:
                            print(line.strip()[:220], flush=True)
                            tick = time.monotonic()
                    code = proc.wait()
                except BaseException:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise
                if code:
                    print(log.read_text(encoding='utf-8')[-2500:], file=sys.stderr)
                    raise RuntimeError(f'{name} exited with code {code}. See {log}')
        if fixture:
            source = ROOT / 'transfer/fixture.json'
            target = out / source.name
            if not target.exists():
                tmp = out / ('.fixture-' + uuid.uuid4().hex)
                shutil.copyfile(source, tmp)
                tmp.rename(target)
            if sha(source) != sha(target):
                raise ValueError('Transfer fixture differs from the source')
        if check:
            check(out)
        elapsed = time.monotonic() - start
        save(marker, dict(commands=commands, study=study, files=files(out), log=log.name,
                          log_sha256=sha(log), stage_wall_seconds=elapsed))
        print(f'Checked {name} in {elapsed:.2f} s including setup and I/O.', flush=True)
        return out

    def finish(self):
        summary = self.root / 'complete.json'
        data = {stage: sha(self.stamps / (stage + '.json')) for stage in self.stages}
        if not summary.exists():
            save(summary, data)
        if read_json(summary) != data:
            raise RuntimeError('Changed stage receipts. Select a new output directory.')
        print('All requested stages passed.', self.root, flush=True)


def verify_new(job):
    s = job.stage
    s('check-transfer', 'transfer', ['report.py'])
    s('check-orders', 'orders', ['audit.py measured', 'prefix.py'])
    s('check-nycorders', 'nycorders', ['check_orders.py measured'])
    s('check-frontier', '.', ['frontier.py'])
    s('check-costgate', 'costgate', ['check.py results'])
    s('check-cert23', 'cert23', ['report.py'])
    s('check-deadlines', 'deadlines', ['check.py measured'])


def fresh(job):
    s = job.stage
    s('preflight', 'cert23', ['verify23.py preflight'])
    s('transfer', 'transfer', ['collect.py @out --workers 2 --preflight-only --resume',
                              'collect.py @out --workers 2 --resume',
                              'report.py @out --write', 'report.py @out'], resume=True, fixture=True)
    s('cert23', 'cert23', ['verify23.py run --source @transfer --output @out',
                          'report.py --source @transfer --output @out --write',
                          'report.py --source @transfer --output @out'], resume=True)
    s('orders', 'orders', ['measure.py @out', 'audit.py @out --write'], resume=True)
    s('nycorders', 'nycorders', ['run.py --output @out --workers 2', 'check_orders.py @out --write'])
    s('frontier.csv', '.', ['frontier.py --orders @nycorders --write --out @out'])
    s('costgate', 'costgate', ['run.py @out', 'check.py @out --deep --write'], resume=True)
    s('deadlines', 'deadlines', ['run.py @out', 'check.py @out --write', 'check.py @out'], resume=True)


def verify_v14(job):
    def proof_check(path):
        assert read_csv(path) == read_csv(OLD / 'nyc/proof/nyc_rows.csv')

    def box_check(path):
        def decisions(folder):
            return [[r[k] for k in ('fixture', 'k', 'lp_count', 'decision')]
                    for r in read_csv(folder / 'grid.csv')]
        assert decisions(path) == decisions(OLD / 'boxes/results')

    s = job.stage
    s('nyc-proof.csv', 'v14/nyc', ['proof/verify.py --csv @out'], check=proof_check)
    s('nyc-check', 'v14/nyc', ['check.py', 'finish_check.py', 'paired_check.py',
                               'evaluate.py --output @metrics'])
    s('archive-check', 'v14/archive', ['verify.py', 'proofs/nyc/verify_nyc.py',
                                       'proofs/six/verify_partition.py'])
    s('skip-check', 'v14/skip', ['verify.py'])
    s('rental-check', 'v14/batch', ['test_rejection.py', 'report.py results',
                                    'review_downstream.py results'])
    s('policy-check', 'v14/acquisition', ['certify.py @out --check', 'report.py @out'], copy=True)
    s('refinement', 'v14/boxes', ['boxes.py --output @out'], check=box_check)


def legacy(job, expected):
    def matches(out):
        obj = json.loads(gzip.decompress((out / 'results/s84031_box.json.gz').read_bytes()))
        assert set(obj['kept']) == set(obj['witnessed']) == expected

    s = job.stage
    s('nyc-run', 'v14/nyc', [
        'search.py --output @results', 'check.py --results @results',
        'finish.py --data @results --output @finish --reps 3',
        'finish_check.py --data @results --output @finish',
        'evaluate.py --results @results --finish @finish --output @metrics'], check=matches)
    s('nyc-cost', 'v14/nyc', ['paired.py --output @out --workers 6', 'paired_check.py --output @out'])
    s('prechecks', 'v14/skip', ['skip.py --output @out', 'large.py --output @out'])
    s('rental-run', 'v14/batch', [
        'batch.py @out', 'witnesses.py @out', 'report.py @out --write', 'report.py @out',
        'downstream.py @out', 'repeat.py @out', 'review_downstream.py @out --write',
        'review_downstream.py @out'], resume=True)
    s('adaptive-run', 'v14/acquisition', [
        'ablate.py --output @out --resume', 'certify.py @out', 'certify.py @out --check',
        'report.py @out'], resume=True)


def v16_studies(job, measure=False, smoke=False):
    names = ('core',) if smoke else ('core', 'tree', 'selector', 'downstream', 'robust', 'refined')
    for name in names:
        commands = ['run.py --run --out @out'] if measure else ['run.py --verify']
        if name == 'robust':
            commands.append('cap.py @out run 1' if measure else 'cap.py measured verify 1')
        job.stage('v16-' + name, 'v16/' + name, commands,
                  resume=measure and name in ('selector', 'downstream', 'robust', 'refined'))


def v17_studies(job, measure=False, smoke=False):
    names = ('guard',) if smoke else ('guard', 'cache', 'branches', 'adaptive', 'groups')
    for name in names:
        command = 'run.py --verify'
        if measure:
            command = 'run.py --run --out @out'
            if name == 'branches':
                command += ' --workers 2'
        job.stage('v17-' + name, 'v17/' + name, [command],
                  resume=measure and name in ('branches', 'adaptive', 'cache'))


def v18_studies(job, measure=False, smoke=False):
    names = ('interface',) if smoke else ('scale', 'close', 'interface', 'interval', 'reports')
    for name in names:
        entry = 'study.py' if name == 'interval' else 'run.py'
        command = entry + (' --run --out @out' if measure else ' --verify')
        job.stage('v18-' + name, 'v18/' + name, [command],
                  resume=measure and name in ('scale', 'close', 'reports'))


def v19_studies(job, measure=False, smoke=False):
    names=('sharp',) if smoke else ('pruned','transfer','robust','sharp','interface','delivery')
    for name in names:
        entry='study.py' if name=='transfer' else 'run.py'
        command=entry+(' --run --out @out' if measure else ' --verify')
        job.stage('v19-'+name, 'v19/'+name, [command])


def v20_studies(job, measure=False, smoke=False):
    names=('close',) if smoke else ('solver','stable','branches','bridge','close','cache')
    for name in names:
        command='run.py'+(' --run --out @out' if measure else ' --verify')
        job.stage('v20-'+name, 'v20/'+name, [command])


def replay(job, smoke):
    # The studies read immutable source data. Each stage uses private outputs and logs.
    # Only verification is parallel. Measured visits keep their own sequence.
    from concurrent.futures import ThreadPoolExecutor
    class Queue:
        def __init__(self):
            self.tasks = []
        def stage(self, *args, **kwargs):
            self.tasks.append((args, kwargs))
    q = Queue()
    if smoke:
        q.stage('preflight', 'cert23', ['verify23.py preflight'])
    verify_new(q)
    if not smoke:
        verify_v14(q)
        v16_studies(q)
    v17_studies(q, smoke=smoke)
    v18_studies(q, smoke=smoke)
    v19_studies(q, smoke=smoke)
    v20_studies(q, smoke=smoke)
    assert len(q.tasks) == (12 if smoke else 42)
    order = ['v18-scale','v19-pruned','v20-bridge','v16-refined','v17-branches','v16-robust','v17-groups','v18-close','check-orders']
    def priority(task):
        name = task[0][0]
        return order.index(name) if name in order else len(order)
    with ThreadPoolExecutor(max_workers=min(5, len(os.sched_getaffinity(0)))) as pool:
        pending = [pool.submit(job.stage, *a, **k) for a, k in sorted(q.tasks,key=priority)]
        for task in pending:
            task.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('verify', 'smoke', 'new', 'v19', 'v18', 'prior', 'v16', 'fresh', 'legacy'))
    parser.add_argument('--output', type=Path, required=True)
    opts = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 10) or not sys.platform.startswith('linux'):
        parser.error('Use Linux and Python 3.10+ with assertions enabled. Python 3.12 is recommended.')
    import fcntl
    target = opts.output.expanduser().resolve()
    if target == ROOT or ROOT.is_relative_to(target) or (target.is_relative_to(ROOT) and
            target.relative_to(ROOT).parts[0] in ('v20', 'v19', 'v18', 'v17', 'v16', 'v14', 'orders', 'nycorders', 'costgate', 'transfer', 'cert23', 'deadlines', 'figures')):
        parser.error('Use a separate directory for the job.')
    release = check_release()
    expected = preflight()
    ident = identity(opts.mode, release)
    target.mkdir(parents=True, exist_ok=True)
    with (target / '.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = Job(target, ident)
        if opts.mode in ('verify','smoke'):
            replay(job,opts.mode=='smoke')
        if opts.mode == 'v16':
            v16_studies(job,measure=True)
        if opts.mode == 'prior':
            v17_studies(job,measure=True)
        if opts.mode == 'new':
            v20_studies(job,measure=True)
        if opts.mode == 'v19':
            v19_studies(job,measure=True)
        if opts.mode == 'v18':
            v18_studies(job,measure=True)
        if opts.mode == 'legacy':
            verify_v14(job)
        if opts.mode == 'fresh':
            fresh(job)
        if opts.mode == 'legacy':
            legacy(job, expected)
        job.finish()


if __name__ == '__main__':
    main()
