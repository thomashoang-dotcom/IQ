"""Regression checks on published data and a separate notebook execution."""
from collections import defaultdict
import csv
from math import ceil
from pathlib import Path
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'experiments/v20'
FRESH = ROOT / 'validation/new/job'


def read(path):
    with path.open(newline='', encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def rows(study, table='summary'):
    return read(REF / study / 'measured' / (table + '.csv'))


class V20Evidence(unittest.TestCase):
    def test_endpoints_and_weak_cycles(self):
        probes = rows('solver', 'bounds')
        self.assertEqual(len(probes), 3243)
        self.assertEqual(len({(p['binary64'], p['k']) for p in probes}), 3243)
        for p in probes:
            a, b = float.fromhex(p['binary64']).as_integer_ratio()
            k = int(p['k'])
            lo, hi = int(p['lo']), int(p['hi'])
            self.assertIn(hi - lo, (0, 1))
            self.assertLessEqual(lo**2 * b**k, a**k << 192)
            self.assertLessEqual(a**k << 192, hi**2 * b**k)
        self.assertEqual(len(rows('solver', 'archived')), 20)
        cycles = [p for p in rows('solver', 'cases') if p['case'] == 'two_cycles']
        self.assertEqual(len(cycles), 4)
        for p in cycles:
            expected = ('exact', '6', '0') if p['method'] == 'unit_uniform' else ('outer', '0', '2748')
            self.assertEqual((p['status'], p['witnessed'], p['all_lp']), expected)

    def test_stable_layouts(self):
        layouts = rows('stable', 'crossed')
        self.assertEqual(len({p['first_five'] for p in layouts}), 120)
        self.assertEqual(sum(int(p['columns']) for p in layouts), 14400)
        self.assertEqual({(p['ordinary_ids'], p['protected_ids']) for p in layouts}, {('9', '0 2 3 4 9')})
        self.assertEqual(sum(int(p['sessions']) for p in rows('stable')), 324)
        self.assertTrue(all(int(p['changed_ids']) == 0 for p in rows('stable')))

    def test_branch_sweep(self):
        self.assertEqual([(p['limit'], int(p['separate']), int(p['shared'])) for p in rows('branches')],
                         [('1', 409, 409), ('2', 714, 519), ('4', 1266, 670), ('all', 2166, 831)])

    def test_close_model_violation(self):
        buckets = {p['bucket']: p for p in rows('close')}
        self.assertTrue(all(int(p['protected_misses']) == 0 for p in buckets.values()))
        self.assertEqual(buckets['first']['smaller'], '73')
        sep = buckets['third_separated']
        self.assertEqual((sep['restricted_misses'], sep['targets'], sep['lost_session']), ('33', '276', '16'))

    def test_report_bytes_and_timings(self):
        trials = rows('bridge', 'trials')
        self.assertEqual(len(trials), 125)
        calls, times = defaultdict(dict), defaultdict(list)
        for p in trials:
            key = p['city'], p['history'], p['rep']
            calls[key][p['arm']] = p
            times[p['city'], p['arm'], p['history']].append(float(p['full_ms']))
        self.assertEqual(len(calls), 25)
        for arms in calls.values():
            self.assertEqual(set(arms), {'omit_share', 'omit', 'single', 'all', 'screen'})
            for key in ('rows', 'payload_bytes', 'payload_sha256', 'status'):
                self.assertEqual(arms['omit'][key], arms['omit_share'][key])
            self.assertEqual(arms['omit']['status'], 'exact')
        table = {(p['city'], p['arm']): p for p in rows('bridge')}
        for key, p in table.items():
            self.assertAlmostEqual(sum(median(v) for k, v in times.items() if k[:2] == key),
                                   float(p['full_ms']), places=5)
        for city, extra in [('dallas', 1789), ('denver', 1104)]:
            self.assertEqual(int(table[city, 'screen']['rows']) - int(table[city, 'omit']['rows']), extra)

    def test_pairs_by_city_and_truth(self):
        paired = rows('bridge', 'paired_alpha')
        self.assertEqual(len(paired), 16)
        self.assertEqual(len({(p['city'], p['truth'], p['other']) for p in paired}), 16)
        for p in paired:
            self.assertEqual((p['eligible'], p['joint']), ('2', '2'))
            self.assertEqual(sum(int(p[f]) for f in ('protected_lower', 'tied', 'protected_higher')), 2)
            if p['other'] == 'omit':
                self.assertEqual(p['tied'], '2')

    def test_return_payback(self):
        self.assertEqual(len(rows('cache', 'trials')), 162)
        for p in rows('cache'):
            saving = float(p['buyer_screen']) - float(p['both'])
            self.assertGreater(saving, 0)
            self.assertEqual(ceil(float(p['build']) / saving), int(p['payback_batches']))

    def test_independent_measurements(self):
        # Elapsed time and quantities derived from it are allowed to vary.
        timed = {'ns', 'ms', 'ms_per_avoided', 'full_savings_fraction',
                 'build', 'buyer_screen', 'catalog', 'both', 'payback_batches'}
        for f in sorted(REF.glob('*/measured/*.csv')):
            path = FRESH / ('v20-' + f.parent.parent.name) / f.name
            a, b = read(f), read(path)
            self.assertEqual(len(a), len(b), f.name)
            for left, right in zip(a, b):
                self.assertEqual(left.keys(), right.keys())
                for key in left.keys() - timed:
                    if not key.endswith('_ms'):
                        self.assertEqual(left[key], right[key], (str(f), key))


if __name__ == '__main__':
    unittest.main()
