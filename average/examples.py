"""Exhaustive controls, a two-threshold example and a sharp witness construction."""
import random

from geometry import analyze, difference, levels, measurement, pair_at, pixels


def all_boxes(width, height, side=1):
    for x1 in range(width):
        for x2 in range(x1 + side, width + 1):
            for y1 in range(height):
                for y2 in range(y1 + side, height + 1):
                    yield [x1, y1, x2, y2]


def exhaustive(frame, target, scale):
    width, height, side = frame['width'], frame['height'], frame['min_side']
    result = set()
    for g in all_boxes(width, height, side):
        if pixels(g) != target['area']:
            continue
        if [measurement(g, b, scale) for b in frame['anchors']] != target['values']:
            continue
        result.add((levels(g, frame['first']), levels(g, frame['second'])))
    return frozenset(result)


def constructions():
    example = (dict(width=6,height=2,min_side=1,anchors=[[1,0,4,2]],
                    first=[[1,0,5,2]],second=[[2,0,5,2]]), dict(area=8,values=[75]), 100)
    pairs = exhaustive(*example)
    assert pairs == {(3, 0), (10, 6)}
    differences = {(difference(pair_at(a,b,1)), difference(pair_at(a,b,7))) for a,b in pairs}
    assert differences == {(1,0), (0,1)}
    assert analyze(pairs)[1][-1] == (3,4)

    intervals = [(j, j-1) for j in range(1,11)] + [(j-1, j) for j in range(1,11)]
    frame = dict(width=419, height=2, min_side=2, anchors=[], first=[], second=[])
    for slot, levels_pair in enumerate(intervals):
        x = slot*21
        if slot:
            frame['anchors'].append([x-1, 0, x, 2])
        for name, rank in zip(('first', 'second'), levels_pair):
            if rank:
                frame[name].append([x, 0, x+9+rank, 2])
    sharp = frame, dict(area=40, values=[0]*19), 0
    pairs = exhaustive(*sharp)
    assert pairs == frozenset(intervals)
    assert analyze(pairs)[2] == pairs
    # Each threshold alone needs its own positive and negative witnesses.
    for j in range(1, 11):
        assert [p for p in pairs if difference(pair_at(*p, j)) == 1] == [(j,j-1)]
        assert [p for p in pairs if difference(pair_at(*p, j)) == -1] == [(j-1,j)]
    return [example, sharp]


def examples():
    rng = random.Random(651297)
    cases = []
    for n in range(144):
        w, h = rng.randint(3,8), rng.randint(3,8)
        side = 1+n%2
        boxes = list(all_boxes(w,h))
        target = rng.choice(list(all_boxes(w,h,side)))
        scale = (0,10,100)[n%3]
        anchors = rng.sample(boxes,rng.randrange(5))
        frame = dict(width=w, height=h, min_side=side, anchors=anchors,
                     first=rng.sample(boxes,rng.randrange(6)),
                     second=rng.sample(boxes,rng.randrange(6)))
        record = dict(area=pixels(target), values=[measurement(target,a,scale) for a in anchors])
        if n%11 == 0:
            frame['anchors'].append([0,0,w,h])
            record['values'].append(0)
        cases.append((frame, record, scale))
    return cases + constructions()
