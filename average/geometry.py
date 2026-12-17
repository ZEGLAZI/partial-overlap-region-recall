"""Attainable region decisions at the ten IoU thresholds 10/20 through 19/20."""
import json
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'verification'))
from verify_records import intersection, measurement, pixels

PACKETS = {
    'mixed': ('experiment/precision_inputs/overlap_100.json', 'experiment/results/witnesses_100.json'),
    'later': ('curator/inputs/packet.json', 'curator/inputs/witnesses.json'),
    'tud': ('curator/transfer/packet.json', 'curator/transfer/witnesses.json'),
    'delay': ('v2/mot15_full/packet.json', 'v2/mot15_full/witnesses.json'),
}


def load(path):
    return json.loads(path.read_text('utf8'))


def identity(frame, index):
    return frame['group'], frame['key'], index


def records(cohort):
    packet = load(ROOT / PACKETS[cohort][0])
    assert packet['scale'] == 100
    for frame in packet['frames']:
        for index, target in enumerate(frame['targets']):
            yield frame, index, target


def levels(rectangle, boxes):
    numerator, denominator = 0, 1
    for box in boxes:
        shared = intersection(rectangle, box)
        union = pixels(rectangle) + pixels(box) - shared
        if shared * denominator > numerator * union:
            numerator, denominator = shared, union
    return sum(20 * numerator >= p * denominator for p in range(10, 20))


def forward(frame, target, scale, rectangle):
    x, y, right, bottom = rectangle
    assert 0 <= x < right <= frame['width'] and 0 <= y < bottom <= frame['height']
    assert min(right - x, bottom - y) >= frame['min_side']
    assert pixels(rectangle) == target['area']
    assert [measurement(rectangle, f, scale) for f in frame['anchors']] == target['values']
    return levels(rectangle, frame['first']), levels(rectangle, frame['second'])


def pair_at(a, b, j):
    return 2 * int(a >= j) + int(b >= j)


def difference(code):
    return code // 2 - code % 2


def upper_support(pairs):
    """Keep maximal positive intervals, one tie, or minimal negative intervals."""
    positive = [(a, b) for a, b in pairs if a > b]
    if positive:
        candidates = positive
    else:
        equal = [(a, b) for a, b in pairs if a == b]
        if equal:
            return {min(equal)}
        candidates = pairs
    support = set()
    largest_a = -1
    for a, b in sorted(candidates, key=lambda p: (p[1], -p[0])):
        if a > largest_a:
            support.add((a, b))
            largest_a = a
    return support


def supports(pairs):
    """Pair subsets supporting the lower and upper endpoints for any common weights."""
    reverse = upper_support({(b, a) for a, b in pairs})
    return {(b, a) for a, b in reverse}, upper_support(pairs)


CURVES = {
    (a, b): tuple(pair_at(a, b, j) for j in range(1, 11))
    for a, b in product(range(11), repeat=2)
}
GAPS = {pair: tuple(map(difference, curve)) for pair, curve in CURVES.items()}


def dominated(first, second):
    return all(a <= b for a, b in zip(GAPS[first], GAPS[second]))


def interval(candidates):
    gaps = [a - b for a, b in candidates]
    return min(gaps), max(gaps)


def check_necessity(pairs, upper):
    """Expose each retained upper endpoint with one nonnegative weight vector."""
    for a, b in upper:
        if a > b:
            indices = set(range(b+1, a+1))
        elif a < b and b-a < 10:
            indices = set(range(1,11)) - set(range(a+1,b+1))
        else:
            indices = set(range(1,11))
        prefix = [0]
        for j in range(1,11):
            prefix.append(prefix[-1] + int(j in indices))
        best = prefix[a]-prefix[b]
        for u, v in pairs:
            if (a,b) == (u,v) or (a == b and u == v):
                continue
            assert prefix[u]-prefix[v] < best


@lru_cache(maxsize=12000)
def analyze(pairs):
    # A marginal binary pair at one threshold still comes from a common target.
    masks = tuple(frozenset(CURVES[p][t] for p in pairs) for t in range(10))
    independent = (sum(min(map(difference, p)) for p in masks),
                   sum(max(map(difference, p)) for p in masks))
    monotone = {p for p, curve in CURVES.items()
                if all(value in mask for value, mask in zip(curve, masks))}
    first, second = map(set, zip(*pairs))
    marginal = {(a, b) for a, b in monotone if a in first and b in second}
    assert pairs <= marginal <= monotone
    bounds = (independent, interval(monotone), interval(marginal), interval(pairs))
    for previous, current in zip(bounds, bounds[1:]):
        assert previous[0] <= current[0] <= current[1] <= previous[1]

    lower, upper = supports(pairs)
    assert len(lower) <= 10 and len(upper) <= 10 and (lower | upper) <= pairs
    # Coordinatewise domination certifies all nonnegative weights at once.
    for pair in pairs:
        assert any(dominated(p, pair) for p in lower)
        assert any(dominated(pair, p) for p in upper)
    check_necessity(pairs, upper)
    check_necessity({(b,a) for a,b in pairs}, {(b,a) for a,b in lower})
    return masks, bounds, frozenset(lower | upper)
