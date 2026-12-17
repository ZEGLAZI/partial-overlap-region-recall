"""Verify withheld outcomes, generate the published bounds and replay targeted rechecks."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from analyse import csv_out, tex_out

ROOT = Path(__file__).resolve().parent
GROUPS = ('Fan', 'CARD-A', 'CARD-B', 'CFD', 'MOT17')
SCALES = (0, 100, 10)
THRESHOLDS = ('1/2', '7/10')


def delta(code):
    return code // 2 - code % 2


def ends(rows):
    return sum(r['low'] for r in rows), sum(r['high'] for r in rows)


def review(rows, width_first):
    low, high = ends(rows)
    undecided = [r for r in rows if r['low'] < r['high']]
    # Packet traversal is the tie break; neither sort key uses the hidden direct outcome.
    if width_first:
        undecided.sort(key=lambda r: r['low'] - r['high'])
    opened = 0
    for r in undecided:
        if low > 0 or high < 0 or low == high:
            break
        value = delta(r['direct'])
        low += value - r['low']
        high += value - r['high']
        opened += 1
    actual = sum(delta(r['direct']) for r in rows)
    assert low <= actual <= high and (low > 0 or high < 0 or low == high == 0)
    return opened


def totals(rows):
    low, high = ends(rows)
    fa, fb = (sum(r['direct'] // 2 for r in rows), sum(r['direct'] % 2 for r in rows))
    return dict(n=len(rows), first=fa, second=fb, direct=fa-fb, low=low, high=high,
                marginal_low=sum(r['marglo'] for r in rows), marginal_high=sum(r['marghi'] for r in rows),
                fixed_pairs=sum(r['fixed'] for r in rows), known_gap=sum(r['low']==r['high'] for r in rows),
                recheck_width=review(rows, True), recheck_file=review(rows, False))


def interval(r):
    return rf'\([{r["low"]},{r["high"]}]\)'


def grouped_summaries(source, dest, tables):
    truths = json.loads((ROOT/'precision_inputs/direct_decisions.json').read_text('utf8'))
    truth = {(r['group'],r['key'],r['j'],t): c for r in truths for t,c in zip(THRESHOLDS,r['codes'])}
    assert len(truth) == len(truths) * 2
    bases, agg, seqrows, omitrows = {}, {}, [], []
    for scale in SCALES:
        groups, seen = defaultdict(list), set()
        for r in json.loads((source/f'witnesses_{scale}.json').read_text('utf8')):
            key = r['group'],r['key'],r['j'],r['threshold']
            assert r['scale'] == scale and key not in seen
            seen.add(key)
            codes = set(map(int, r['witnesses']))
            assert truth[key] in codes
            if scale == 0:
                bases[key] = codes
            else:
                assert bases[key] <= codes
            first = [c//2 for c in codes]
            second = [c%2 for c in codes]
            groups[r['group'],r['threshold']].append(dict(seq=r['sequence'],key=r['key'],j=r['j'],
                low=min(map(delta,codes)),high=max(map(delta,codes)),direct=truth[key],fixed=len(codes)==1,
                marglo=min(first)-max(second),marghi=max(first)-min(second)))
        assert seen == truth.keys()
        for (group,t), rows in groups.items():
            fields = dict(group=group, threshold=t, scale=scale)
            agg[group,t,scale] = dict(**fields,**totals(rows))
            for seq in sorted({r['seq'] for r in rows}):
                seqrows.append(dict(**fields,sequence=seq,**totals([r for r in rows if r['seq']==seq])))
                if group!='CFD':
                    omitrows.append(dict(**fields,omitted=seq,**totals([r for r in rows if r['seq']!=seq])))
    with (ROOT/'results/paired_ranking_sensitivity.csv').open(encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            if row['order']=='Original' and row['anchors']=='20':
                t = {'0.50':'1/2','0.70':'7/10'}[row['threshold']]
                a = agg['Fan',t,0]
                assert tuple(a[f] for f in ('first','second','low','high')) == tuple(
                    int(row[f]) for f in ('first_hits','second_hits','paired_low','paired_high'))
    # Independent existing per-target direct readout for each of the 108 road targets.
    with (ROOT/'inputs/control_iou.csv').open(encoding='utf8') as stream:
        panels = {row['key']:row['group'] for row in truths if row['group'] in ('CARD-A','CARD-B')}
        seen = set()
        for r in csv.DictReader(stream):
            if r['key'] not in panels:
                continue
            seen.add((r['key'],int(r['gt'])))
            for t,level in zip(THRESHOLDS,(0.5,0.7)):
                a, b = [float(r[col])>=level for col in ('intersection_iou','direct_iou')]
                assert 2*a+b == truth[panels[r['key']],r['key'],int(r['gt']),t]
        assert len(seen) == 108
    csv_out(dest/'precision_summary.csv', list(agg.values()))
    csv_out(dest/'precision_sequences.csv', seqrows)
    csv_out(dest/'precision_leave_one.csv', omitrows)
    main_table, rechecks = [], []
    for group in GROUPS:
        for t, label in zip(THRESHOLDS,('0.50','0.70')):
            z, h, d = (agg[group,t,s] for s in SCALES)
            main_table.append([group,label,z['n'],f"{z['first']}/{z['second']}",interval(z),interval(h),interval(d)])
            rechecks.append([group,label,h['n'],h['fixed_pairs'],h['known_gap'],h['n']-h['known_gap'],
                             h['recheck_width'],h['recheck_file']])
    tex_out(tables/'decision_precision_main.tex',main_table)
    tex_out(tables/'decision_precision_rechecks.tex',rechecks)
    detail, omission = [], []
    for group in GROUPS:
        for r in [v for v in seqrows if v['group']==group and v['threshold']=='1/2' and v['scale']==100]:
            s = r['sequence']
            label = s.rsplit('/',1)[-1].replace('_',r'\_')
            other = next(v for v in seqrows if v['group']==group and v['sequence']==s and v['threshold']=='7/10' and v['scale']==100)
            detail.append([group,label,r['n'],interval(r),r['direct'],interval(other),other['direct']])
        for t, label in zip(THRESHOLDS,('0.50','0.70')):
            items = [v for v in omitrows if v['group']==group and v['threshold']==t and v['scale']==100]
            if not items:
                continue
            omission.append([group,label,len(items),sum(v['low']>0 for v in items),sum(v['high']<0 for v in items),
                             sum(v['low']<=0<=v['high'] for v in items),min(v['low'] for v in items),max(v['high'] for v in items)])
    tex_out(tables/'decision_precision_sequences.tex',detail)
    tex_out(tables/'decision_precision_omission.tex',omission)
    print('All',len(truths)*len(SCALES)*len(THRESHOLDS),'direct decisions are attainable.',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('witness_folder', type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--tables',type=Path,required=True)
    args = parser.parse_args()
    grouped_summaries(args.witness_folder,args.out,args.tables)
