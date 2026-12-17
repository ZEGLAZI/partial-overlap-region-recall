"""Compute annotation-based threshold counts separately from the geometry solver."""
import argparse
import csv
import sys
from itertools import chain
from pathlib import Path

from geometry import HERE, PACKETS, ROOT, forward, identity, load, pair_at, records


def initial_answers(mot_archive, crack_frames_file):
    sys.path.insert(0, str(ROOT / 'experiment'))
    from precision_export import crack_frames, mot_frames, road_frames

    source = chain(road_frames(), mot_frames(mot_archive), crack_frames(crack_frames_file))
    frames = {(f['group'], f['key']): f
              for f in load(ROOT / PACKETS['mixed'][0])['frames']}
    for group, sequence, key, width, height, side, anchors, first, second, targets in source:
        frame = frames.pop((group, key))
        assert (sequence, width, height, side) == tuple(frame[k] for k in ('sequence','width','height','min_side'))
        for name, boxes in [('anchors', anchors), ('first', first), ('second', second)]:
            assert [list(map(int, box)) for box in boxes] == frame[name]
        assert len(targets) == len(frame['targets'])
        for j, box in enumerate(targets):
            scores = forward(frame, frame['targets'][j], 100, list(map(int, box)))
            yield group, key, j, *scores
    assert not frames


def read_answers(cohort):
    if cohort == 'mixed':
        source = load(ROOT / 'experiment/precision_inputs/direct_decisions.json')
        decisions = {identity(r, r['j']): r['codes'] for r in source}
        answers = {}
        with (HERE / 'mixed_answers.csv').open(encoding='ascii', newline='') as stream:
            for row in csv.DictReader(stream):
                key = identity(row, int(row['j']))
                a, b = int(row['a']), int(row['b'])
                assert decisions.pop(key) == [pair_at(a, b, 1), pair_at(a, b, 5)]
                answers[key] = (a, b)
        assert not decisions
        return answers

    folder = (ROOT / PACKETS[cohort][0]).parent
    kept = {(r['key'], r['j']): r for r in load(folder / 'custodian.json')}
    answers = {}
    for frame, j, target in records(cohort):
        annotation = kept.pop((frame['key'], j))
        result = forward(frame, target, 100, annotation['rect'])
        for label, count in zip(('a', 'b'), result):
            score = annotation[label]
            i, u = score['i'], score['u']
            assert count == sum(u > 0 and 20 * i >= p * u for p in range(10, 20))
        answers[identity(frame, j)] = result
    assert not kept
    return answers


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mot17_labels', type=Path)
    parser.add_argument('crack_frames', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    rows = list(initial_answers(args.mot17_labels, args.crack_frames))
    assert len(rows) == 1090
    with args.destination.open('x', encoding='ascii', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['group', 'key', 'j', 'a', 'b'])
        writer.writerows(rows)
    print('Wrote', len(rows), 'mixed-packet replies.')
