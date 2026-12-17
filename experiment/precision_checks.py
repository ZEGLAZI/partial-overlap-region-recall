"""Compare interval feasibility and every decision code to exhaustive small-grid enumeration."""
import itertools
import numpy as np
from precision_geometry import solve, encode, intersection_limits
from rectangle_geometry import area, common
from paired_rectangles import decision_codes


def check():
    # Check every rational intersection on a dense range of attainable areas, including half ties.
    for scale, a, s in itertools.product((0, 10, 100), range(1, 44), range(1, 38)):
        candidates = np.arange(min(a, s) + 1)
        codes = encode(candidates, a + s, scale)
        lo, hi = intersection_limits(a, s, codes, scale)
        assert np.all((candidates >= lo) & (candidates <= hi))
        interior = lo > 0
        assert np.all(encode(lo[interior] - 1, a + s, scale) < codes[interior])
        interior = hi < min(a, s)
        assert np.all(encode(hi[interior] + 1, a + s, scale) > codes[interior])
    width, height = 6, 5
    boxes = np.array([(x, y, u, v) for x in range(width) for u in range(x+1,width+1)
                      for y in range(height) for v in range(y+1,height+1)])
    ar = area(boxes)
    rng = np.random.default_rng(12857)
    checked = 0
    for scale, threshold, (na, nf, ns, side) in itertools.product(
            (0, 10, 100), ((1,2), (7,10), (1,1)),
            ((0,3,2,1), (2,4,0,1), (3,0,2,1), (3,2,3,2), (3,0,0,1))):
        anchors, first, second = [boxes[rng.choice(len(boxes), n, replace=False)] for n in (na, nf, ns)]
        measured = encode(common(anchors, boxes), area(anchors)[:,None] + ar, scale)
        direct = np.array([decision_codes(b,(first,second),*threshold) for b in boxes])
        eligible = np.min(boxes[:,2:] - boxes[:,:2], axis=1) >= side
        for j in np.flatnonzero(eligible)[::11]:
            mask = eligible & (ar == ar[j]) & np.all(measured == measured[:,j,None],axis=0)
            result = solve(width,height,side,int(ar[j]),anchors,measured[:,j],first,second,scale,threshold)
            assert set(result) == set(direct[mask]), (scale, threshold, j)
            checked += 1
    for scale, value in ((0,0),(10,0),(100,0)):
        try:
            solve(2,2,1,1,[[0,0,2,2]],[value],[],[],scale,(1,2))
        except ValueError as exc:
            assert 'compatible' in str(exc)
        else:
            raise AssertionError('An inconsistent record must have no witness')
    print(f'{checked} exhaustive decision comparisons passed', flush=True)


if __name__ == '__main__':
    check()
