"""Verify ten-threshold witnesses, bounds, weight changes and annotation counts."""
import argparse
import csv
import io
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from answers import read_answers
from examples import constructions
from geometry import HERE, PACKETS, ROOT, analyze, forward, identity, load, records
from tables import table_rows

sys.path.insert(0, str(ROOT / 'curator'))
from replay import decision

TUD_POOL = 'Both TUD videos'
DELAY_POOL = 'Three delay videos'
SCOPES = ('Fan', 'CARD-A', 'CARD-B', 'CrackForest', 'MOT17 first', 'MOT17 second',
          'TUD-Campus', 'TUD-Stadtmitte', TUD_POOL, 'ETH-Sunnyday', 'KITTI-13',
          'PETS09-S2L1', DELAY_POOL)
METHODS = ('threshold', 'monotone', 'marginal', 'common')


@dataclass(frozen=True)
class Occurrence:
    key: tuple
    bounds: dict
    levels: frozenset
    support_size: int


def populations(cohort, frame):
    if cohort == 'mixed':
        names = {'CFD': 'CrackForest', 'MOT17': 'MOT17 first'}
        return [names.get(frame['group'], frame['group'])]
    if cohort == 'later':
        return ['MOT17 second']
    return [frame['sequence'], TUD_POOL if cohort == 'tud' else DELAY_POOL]


def reconstruct(cohort):
    source = load(ROOT / PACKETS[cohort][1])
    binary = {(identity(row, row['j']), row['threshold']): frozenset(map(int, row['witnesses']))
              for row in source}
    stored = load(HERE / 'witnesses' / (cohort + '.json'))
    groups = defaultdict(list)
    for (frame, j, target), row in zip(records(cohort), stored, strict=True):
        key = identity(frame, j)
        assert identity(row, row['j']) == key
        states = set()
        for a, b, *rect in row['states']:
            assert (a, b) == forward(frame, target, 100, rect)
            assert (a, b) not in states
            states.add((a, b))
        assert states
        levels = frozenset(states)
        masks, intervals, support = analyze(levels)
        if cohort == 'mixed' and key == ('MOT17','MOT17-09/473',4):
            assert levels == {(a,b) for a in range(11) for b in range(11) if abs(a-b) <= 1}
            assert len(support) == 20 and all(len(m)==4 for m in masks)
            assert intervals[2:] == ((-10,10), (-1,1))
        for t, threshold in ((0, '1/2'), (4, '7/10')):
            assert binary.pop((key, threshold)) == masks[t]
        item = Occurrence(key, dict(zip(METHODS, intervals)), levels, len(support))
        for population in populations(cohort, frame):
            groups[population].append(item)
    assert not binary
    return groups


def schedule(items, method, answers):
    """Replay a fixed public order. Only requested count pairs are used for updates."""
    low = sum(item.bounds[method][0] for item in items)
    high = sum(item.bounds[method][1] for item in items)
    queried, sequence = [], []
    prefix = 0
    for index, item in enumerate(items, 1):
        if decision(low, high) is not None:
            break
        a, b = item.bounds[method]
        if a == b:
            continue
        first, second = answers[item.key]
        assert (first, second) in item.levels
        low += first - second - a
        high += first - second - b
        queried.append(item.key)
        frame = item.key[1]
        if not sequence or frame != sequence[-1]:
            sequence.append(frame)
        prefix = index
    assert decision(low, high) is not None
    info = dict(prefix=prefix, checks=len(queried), openings=len(sequence),
                distinct_frames=len(set(sequence)), final_low=low, final_high=high)
    return info, set(queried)


def summarize(population, items, answers):
    row = dict(population=population, targets=len(items))
    for m in METHODS:
        row[m + '_low'] = sum(t.bounds[m][0] for t in items)
        row[m + '_high'] = sum(t.bounds[m][1] for t in items)
    row['narrower_than_monotone'] = sum(t.bounds['common'] != t.bounds['monotone'] for t in items)
    row['narrower_than_marginal'] = sum(t.bounds['common'] != t.bounds['marginal'] for t in items)
    row['all_pairs'] = sum(len(t.levels) for t in items)
    row['endpoint_pairs'] = sum(t.support_size for t in items)
    row['max_endpoint_pairs'] = max(t.support_size for t in items)
    orders = {'file': items, 'width': sorted(items, key=lambda t:
              t.bounds['marginal'][0] - t.bounds['marginal'][1])}
    results = []
    for name, sequence in orders.items():
        outer, outer_set = schedule(sequence, 'marginal', answers)
        inner, inner_set = schedule(sequence, 'common', answers)
        assert inner_set <= outer_set
        for metric in ('checks', 'openings', 'distinct_frames', 'prefix'):
            assert inner[metric] <= outer[metric]
        for method, result in [('marginal', outer), ('common', inner)]:
            results.append(dict(population=population, order=name, method=method, **result))
    # Complete-answer comparison after order selection and replay.
    actual = 0
    for item in items:
        a, b = answers[item.key]
        assert (a, b) in item.levels
        actual += a-b
    assert row['common_low'] <= actual <= row['common_high']
    for r in results:
        assert r['final_low'] <= actual <= r['final_high']
        assert decision(r['final_low'], r['final_high']) == decision(actual, actual)
    row['observed'] = actual
    return row, results


def tud_weighting(bounds):
    # The per-video interval endpoints are on a common scale after dividing by 10N.
    campus, city = (next(s for s in bounds if s['population'] == name)
                    for name in ('TUD-Campus', 'TUD-Stadtmitte'))
    result = {}
    for method in METHODS:
        lo1, lo2 = (Fraction(s[method + '_low'], 10*s['targets']) for s in (campus, city))
        hi1, hi2 = (Fraction(s[method + '_high'], 10*s['targets']) for s in (campus, city))
        result[method] = dict(equal_video_low=str((lo1+lo2)/2),
                              equal_video_high=str((hi1+hi2)/2),
                              campus_weight_at_lower_zero=str(lo2/(lo2-lo1)))
    return result


def collect():
    rows, checks = {}, {}
    for cohort in PACKETS:
        groups = reconstruct(cohort)
        answers = read_answers(cohort)
        assert set(answers) == {item.key for group in groups.values() for item in group}
        for label, items in groups.items():
            rows[label], checks[label] = summarize(label, items, answers)
    assert set(rows) == set(SCOPES)
    ordered = [rows[name] for name in SCOPES]
    unique = [r for r in ordered if r['population'] not in (TUD_POOL, DELAY_POOL)]
    totals = {k:sum(r[k] for r in unique) for k in ('targets', 'all_pairs', 'endpoint_pairs')}
    totals['largest_support'] = max(r['max_endpoint_pairs'] for r in unique)
    totals['binary_projections'] = 2*totals['targets']
    totals['tud_weights'] = tud_weighting(ordered)
    return ordered, [row for name in SCOPES for row in checks[name]], totals


def csv_text(rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def outputs():
    constructions()
    rows, checks, totals = collect()
    print(totals['targets'], 'occurrences,', totals['all_pairs'], 'witnesses,',
          totals['endpoint_pairs'], 'endpoint witnesses.', flush=True)
    return {'intervals.csv': csv_text(rows), 'checks.csv': csv_text(checks),
            'totals.json': json.dumps(totals, indent=2) + '\n', **table_rows(rows,checks)}


def verify(resolve=False):
    if not __debug__:
        raise RuntimeError('Run the verification with assertions enabled.')
    if resolve:
        from resolve import verify_geometry
        verify_geometry()
    for name, value in outputs().items():
        (HERE / 'results' / name).write_text(value,encoding='utf8',newline='\n')
    from time_blocks import expected_digest
    with (HERE/'results/block_times.csv').open(encoding='utf8',newline='') as stream:
        timings = list(csv.DictReader(stream))
    assert [row['run'] for row in timings] == list(map(str, range(1,6)))
    assert {row['sha256_lf_output'] for row in timings} == {expected_digest()}
    seconds = [float(row['wall_seconds']) for row in timings]
    print('Archived solver median %.2f s, range %.2f to %.2f s.' %
          (statistics.median(seconds), min(seconds), max(seconds)))
    print('PASS. Verified ten-threshold bounds, endpoint subsets, direct decisions and matched orders.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resolve', action='store_true', help='rebuild both independent geometric solvers')
    verify(parser.parse_args().resolve)
