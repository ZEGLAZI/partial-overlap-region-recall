"""Post-hoc matched control for the two support definitions at 30 windows.

For the annotation-intersection arm, remove only diminishing returns and reuse
the same support matrix, original tie order, mask scores, margins and readout.
"""
import argparse
from pathlib import Path

import numpy as np

from acquisition import Support, emit, facility
from analyse import MAIN, LABEL, Paired, ci_text, csv_out, read, tex_out
from selection import overlap, padded

ROOT = Path(__file__).resolve().parent


def annotation_support(windows, annotations, train):
    regions = []
    for frame in train:
        matches = overlap(windows[frame], annotations[frame]) > 0
        for column in matches.T:
            regions.append(windows[frame][column])
    return Support(regions)


def run(result, tables):
    with np.load(ROOT/'inputs/candidate_banks.npz', allow_pickle=False) as bank:
        keys, groups, sequences, folds = (bank[name][:613] for name in ('keys','groups','seq','folds'))
        boxes, scores, gt, ptr = (bank[name] for name in ('boxes','scores','gt','offsets'))
    with np.load(ROOT/'inputs/coarse_windows.npz', allow_pickle=False) as source:
        windows = source['windows']
        if not np.array_equal(keys, source['keys']):
            raise ValueError('Different stereo pairs in the two input files.')
    annotations = [gt[ptr[i]:ptr[i+1]] for i in range(len(keys))]
    existing = {}
    saved_windows = {}
    for phase in ('b1','transfer'):
        for row in read(result/f'acquisition_{phase}.csv'):
            existing[row['key'],int(row['gt'])] = row
        with np.load(result/f'acquisition_{phase}_ids.npz', allow_pickle=False) as record:
            policy = record['policies'].tolist().index('intersection')
            for key, order in zip(record['keys'], record['windows'][:,policy]):
                saved_windows[str(key)] = order
    rows, frame_keys, window_ids, output_ids = [], [], [], []
    for fold in (0,1,2,3,4,-1):
        fit = groups == 'B1'
        if fold >= 0:
            train = np.flatnonzero(fit & (folds != fold))
            test = np.flatnonzero(fit & (folds == fold))
        else:
            train, test = np.flatnonzero(fit), np.flatnonzero(~fit)
        assert not set(sequences[train]).intersection(sequences[test])
        support = annotation_support(windows, annotations, train)
        for i in test:
            matrix = support.similarity(windows[i])
            assert np.array_equal(facility(matrix), saved_windows[keys[i]])
            picked = np.argsort(-matrix.sum(axis=1), kind='stable')[:30]
            candidates = (15*np.sort(picked)[:,None] + np.arange(15)).ravel()
            predicted = candidates[emit(boxes[i,candidates], scores[i,candidates])]
            frame_keys.append(keys[i])
            window_ids.append(picked)
            output_ids.append(predicted)
            value = overlap(padded(boxes[i,predicted],fold), annotations[i]).max(axis=0)
            for j, single in enumerate(value):
                original = existing[keys[i],j]
                rows.append(dict(group=groups[i],seq=sequences[i],key=keys[i],gt=j,
                                 mask_single=float(original['singleton_30']),
                                 mask_greedy=float(original['opportunity_30']),
                                 intersect_single=single,intersect_greedy=float(original['intersection_30'])))
    assert len(rows) == 741 and len(frame_keys) == 613
    csv_out(result/'support_ablation_regions.csv', rows)
    np.savez_compressed(result/'support_ablation_ids.npz',keys=frame_keys,
                        windows=np.asarray(window_ids,dtype=np.int8),ids=np.asarray(output_ids,dtype=np.int16))
    sampler = Paired(rows)
    comparisons, tab = [], []
    for group in MAIN:
        for label, field in [('Successful masks','mask'),('Annotation intersections','intersect')]:
            counts = []
            for t in (50,70):
                pair = sampler.contrast(group,field+'_greedy',field+'_single',
                                        lambda row, method: row[method] >= t/100,threshold=t)
                comparisons.append(pair)
                counts.append(pair)
            p, q = counts
            tab.append([LABEL[group],label,f"{p['b']} / {q['b']}",f"{p['a']} / {q['a']}",
                        p['gains'],p['losses'],ci_text(p)])
            print(group,label,p['b'],p['a'],p['gains'],p['losses'],ci_text(p),flush=True)
    csv_out(result/'support_ablation_paired.csv',comparisons)
    tex_out(tables/'decision_support_ablation.tex',tab)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    options = parser.parse_args()
    run(options.out,options.tables)
