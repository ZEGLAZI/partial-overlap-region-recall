"""Evaluate one overlap-only packet in isolation. No annotation or direct result is read."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from precision_geometry import solve


def evaluate_frame(task):
    frame, scale = task
    results = []
    for j, target in enumerate(frame['targets']):
        for p, q in ((1, 2), (7, 10)):
            patterns = solve(frame['width'], frame['height'], frame['min_side'], target['area'],
                             frame['anchors'], target['values'], frame['first'], frame['second'], scale, (p, q))
            results.append(dict(group=frame['group'], sequence=frame['sequence'], key=frame['key'],
                                j=j, threshold=f'{p}/{q}', scale=scale,
                                witnesses={str(k): patterns[k] for k in sorted(patterns)}))
    return results


def evaluate(source, dest, workers=1):
    with source.open(encoding='utf8') as stream:
        packet = json.load(stream)
    tasks = [(f, packet['scale']) for f in packet['frames']]
    if workers < 1:
        raise ValueError('Worker count must be positive')
    if workers == 1:
        results = list(map(evaluate_frame, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(evaluate_frame, tasks))
    rows = [r for frame in results for r in frame]
    with dest.open('w', encoding='utf8') as stream:
        json.dump(rows, stream, separators=(',', ':'))
        stream.write('\n')
    print(f'{len(rows)} target/threshold results, scale {packet["scale"]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    evaluate(args.packet, args.output, args.workers)
