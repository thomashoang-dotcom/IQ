"""Read-only consistency tests of the six v19 evidence sets. Standard library only."""
import csv
import gzip
import json
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from statistics import mean, median

EXP = Path(__file__).resolve().parents[1] / 'experiments'
V19 = EXP / 'v19'


def rows(study, name, version='v19'):
    with (EXP / version / study / 'measured' / (name + '.csv')).open(newline='') as stream:
        return list(csv.DictReader(stream))


def group(records, *fields):
    out = defaultdict(list)
    for r in records:
        out[tuple(r[k] for k in fields)].append(r)
    return out


def ids(s):
    return set(map(int, s.split()))


class Evidence19(unittest.TestCase):
    def test_pruned_redundancy_and_lp_counts(self):
        records = rows('pruned', 'trials_runs')
        groups = group(records, 'tag', 'condition')
        self.assertEqual((len(records), len(groups)), (32, 6))
        removed = 0
        for s in rows('pruned', 'trials_summary'):
            t = groups[s['tag'], s['condition']]
            self.assertEqual(len(t), 2 * int(s['pairs']))
            self.assertEqual(len({r['id_digest'] for r in t}), 1)
            self.assertEqual({r['ids'] for r in t}, {s['ids']})
            if s['condition'] == 'clean':
                removed += 14 - int(s['after_probes'])
            else:
                self.assertEqual(int(s['viable']), 1)
                self.assertEqual(float(s['separate_row']), float(s['transfer_row']))
            for arm, prefix in [('omit', 'separate'), ('omit_share', 'transfer')]:
                selected = [r for r in t if r['arm'] == arm]
                self.assertEqual(sum(int(r['position']) for r in selected), len(selected) // 2)
                for r in selected:
                    self.assertEqual(int(r['probes']), 14)
                    self.assertGreaterEqual(int(r['all_lp']), 14+int(r['after_probes'])+int(r['row_lp']))
                    self.assertLessEqual(float(r['probe_seconds']), float(r['seconds']))
                for k, suffix in [('row_lp', 'row'), ('all_lp', 'total'), ('seconds', 's')]:
                    self.assertAlmostEqual(median(float(r[k]) for r in selected), float(s[prefix+'_'+suffix]))
            self.assertAlmostEqual(float(s['separate_s'])/float(s['transfer_s']), float(s['speedup']))
        self.assertEqual(removed, 28)
        for t in rows('pruned', 'trials_cases'):
            self.assertEqual((t['turns'], t['misses'], t['full']), ('15','0','1'))
            self.assertEqual(len(ids(t['retained_target_ids'])), int(t['targets']))

    def test_transfer_identical_ids_and_paired_buyers(self):
        times = rows('transfer', 'times')
        histories = group(times, 'city', 'history')
        self.assertEqual((len(times), len(histories)), (20, 5))
        for (city, key), ts in histories.items():
            self.assertEqual(len(ts), 4)
            self.assertEqual({(t['arm'],t['position']) for t in ts},
                             {(a,b) for a in ['omit','omit_share'] for b in ['0','1']})
            results = set()
            for t in ts:
                p = V19/'transfer'/'measured'/f"{city}-{key}-{t['rep']}-{t['arm']}.gz"
                with gzip.open(p,'rt') as stream:
                    proof = json.load(stream)
                self.assertEqual(proof['outer'], proof['seen'])
                self.assertEqual(len(proof['outer']), int(t['rows']))
                self.assertEqual(t['status'], 'exact')
                self.assertAlmostEqual(float(t['combined_s']),float(t['search_s'])+float(t['prep_s']))
                results.add(tuple(proof['outer']))
            self.assertEqual(len(results), 1)
        buyers = group(rows('transfer', 'buyers'), 'city','truth','seed')
        self.assertEqual(len(buyers), 8)
        for pair in buyers.values():
            self.assertEqual({r['arm'] for r in pair}, {'omit','omit_share'})
            self.assertTrue(all(r['turns']=='15' and r['misses']=='0' for r in pair))
            self.assertEqual(len({(r['history'],r['retained'],r['alpha']) for r in pair}), 1)
        for r in rows('transfer','paired_alpha'):
            self.assertEqual((r['eligible'],r['joint'],r['tied']), ('2','2','2'))

    def test_first_close_alternatives_keep_the_same_interviews(self):
        sampled = [r for r in rows('close', 'cases','v18') if r['protocol']=='first'
                   and r['condition']=='flip' and r['segment']=='trigger']
        by_id = {(r['arm']+'-'+r['index'],r['output']): r for r in sampled}
        self.assertEqual(len(by_id), 2*89)
        self.assertEqual(len({r['history'] for r in sampled}),75)
        self.assertEqual(sum(int(r['targets']) for r in sampled if r['output']=='observed'),420)
        self.assertEqual(sum(int(r['misses']) for r in sampled),0)
        altered = rows('robust','adaptive_cases')
        self.assertEqual((len(altered),len({r['history'] for r in altered})),(49,40))
        for r in altered:
            o = by_id[r['buyer'],'observed']
            p = by_id[r['buyer'],'protected']
            self.assertEqual((r['history'],r['first']), (o['history'],o['opportunity']))
            self.assertEqual(r['history'], p['history'])
            self.assertEqual(int(r['charged_turns']),15)
            lost = ids(r['ordinary_missed_ids'])
            self.assertTrue(lost and lost <= ids(p['ids'])-ids(o['ids']))
            self.assertEqual(int(r['targets'])-int(r['ordinary_kept']),len(lost))
            self.assertEqual(r['protected_kept'],r['targets'])

    def test_fixed_reversal_and_consistent_zero_recall(self):
        pairs = rows('robust','fixed_pairs')
        self.assertEqual(len(pairs),14)
        self.assertEqual([r['question'] for r in pairs if r['truthful']!=r['recorded']],['2'])
        buyers = rows('robust','fixed_cases')
        self.assertEqual(len({r['history'] for r in buyers}),1)
        self.assertEqual(sorted(int(r['ordinary_missed']) for r in buyers),[0,0,45])
        self.assertEqual(sum(int(r['protected_missed']) for r in buyers),0)
        for r in rows('robust','rational'):
            self.assertEqual(Fraction(r['delta']),Fraction(1,2**int(r['k'])))
            self.assertEqual((r['ordinary_rows'],r['ordinary_kept']),('1','0'))
            self.assertEqual((r['protected_rows'],r['protected_kept']),(r['rows'],r['targets']))

    def test_fourteen_distinct_comparisons(self):
        tests = rows('sharp','summary')
        self.assertEqual(Counter(t['catalog'] for t in tests), {'29':8, '1002':8})
        for t in tests:
            n = int(t['catalog'])
            self.assertEqual((t['range_turns'],t['comparisons'],t['distinct_pairs']),('1','14','14'))
            self.assertEqual(Fraction(t['original_pair_gap']), Fraction(21,32*2**int(t['exponent'])))
            self.assertGreater(float(t['alternate_min_gap_lower']),0)
            self.assertEqual((int(t['original_targets']),int(t['protected_kept_targets'])),(n-1,n-1))
            self.assertEqual((t['ordinary_kept_targets'],t['ordinary_size']),('0','1'))
            self.assertEqual(Fraction(t['alternate_protected_precision']),Fraction(1,n))

    def test_column_permutations_and_guard(self):
        expected=set(permutations(range(5)))
        for (method,), trials in group(rows('interface','columns'),'method').items():
            self.assertEqual({tuple(map(int,t['order'].split())) for t in trials},expected)
            self.assertTrue(all(9 in ids(t['ids']) and t['turns']=='8' for t in trials))
            self.assertEqual(sum(ids(t['ids'])=={9} for t in trials),120 if method=='v19' else 48)
        cases=group(rows('interface','cases'),'condition','index','selector')
        self.assertEqual(len(cases),324)
        failed={}
        for key,pair in cases.items():
            self.assertEqual({t['method'] for t in pair},{'v18','v19'})
            self.assertEqual(len({(t['ids'],t['history'],t['turns']) for t in pair}),1)
            for t in pair:
                self.assertEqual(bool(t['alpha']),t['full']=='1')
                self.assertEqual(len(ids(t['missed_ids'])),int(t['misses']))
            if pair[0]['full']=='0':
                failed[key]=ids(pair[0]['missed_ids'])
        self.assertEqual((len(failed),sum(map(len,failed.values()))),(7,13))
        for r in rows('interface','protected'):
            self.assertTrue(failed.pop((r['condition'],r['index'],r['selector']))<=ids(r['ids']))
            self.assertEqual(r['misses'],'0')
        self.assertFalse(failed)

    def test_serialized_report_rotations(self):
        seq=rows('delivery','sequences')
        self.assertEqual(len(seq),162)
        blocks=group(seq,'city','seed')
        self.assertEqual(len(blocks),9)
        for trials in blocks.values():
            orders=group(trials,'rep')
            self.assertEqual({tuple(x['arm'] for x in sorted(order,key=lambda z:z['position']))
                               for order in orders.values()}, set(permutations(('all','screen','verify+screen'))))
        for s in rows('delivery','summary'):
            t=[r for r in seq if (r['city'],r['arm'])==(s['city'],s['arm'])]
            for k in ['first','narrow','combined','both_with_fit','both_reports','both_bytes']:
                total=sum(median(float(r[k]) for r in seed) for seed in group(t,'seed').values())
                self.assertAlmostEqual(total,float(s[k]))
        visits=rows('delivery','trials')
        self.assertEqual(len(visits),324)
        for r in visits:
            self.assertEqual((r['turns'],r['misses'],r['truth']),('15','0','linear'))
            self.assertGreater(int(r['bytes']),0)
            self.assertAlmostEqual(float(r['total_ms']),sum(float(r[k+'_ms']) for k in
                                  ['filter','transform','index','neighbors','encode']))

    def test_paired_report_slack(self):
        # Every arm was measured six times. Count each user once per visit.
        visits=rows('delivery','trials')
        for s in rows('delivery','paired_alpha'):
            def matches(arm):
                return {r['seed']:float(r['alpha']) for r in visits if r['city']==s['city']
                        and r['visit']==s['visit'] and r['arm']==arm and r['rep']=='0'
                        and r['full']=='1' and r['truth']==s['truth']}
            left,right=matches(s['left']),matches(s['right'])
            self.assertEqual(set(left),set(right))
            self.assertEqual((s['eligible'],s['joint'],len(left)),('3','3',3))
            for arm,values in [('left',left),('right',right)]:
                self.assertAlmostEqual(mean(values.values()),float(s['alpha_'+arm]))
            delta=[left[k]-right[k] for k in left]
            self.assertEqual((sum(d < -1e-12 for d in delta),sum(abs(d)<=1e-12 for d in delta),
                              sum(d > 1e-12 for d in delta)),tuple(int(s[k]) for k in ('lower','tie','higher')))


if __name__=='__main__':
    unittest.main()
