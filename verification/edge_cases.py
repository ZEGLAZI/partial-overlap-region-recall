"""Independent finite examples for the rounding, recall and selection arguments."""
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
from acquisition import facility
from joint_cells import atoms, checked
from list_oracle import solve as solve_oracle
from paired_rectangles import paired_rectangles
from precision_geometry import intersection_limits, solve
from selection import nms_fill


def check_rounding():
    cases = 0
    ties = 0
    for a, s, d in product(range(1, 23), range(1, 24), (10, 100)):
        maximum = min(a, s)
        eligible = {z: [] for z in range(d+1)}
        for n in range(maximum+1):
            value = Fraction(d * n, a + s - n)
            ties += value.denominator == 2
            eligible[int(value + Fraction(1,2))].append(n)
        lo, hi = intersection_limits(a, s, np.arange(d+1), d)
        for z, actual in eligible.items():
            assert list(range(int(lo[z]), int(hi[z])+1)) == actual
            cases += 1
    assert ties
    return cases, ties


def check_gap():
    # One target can occupy either of two pixels. The single-occurrence gap skips zero.
    a, b = [[0,0,1,1]], [[1,0,2,1]]
    for d, tau in product((0,10,100), ((1,2),(1,1))):
        assert set(solve(2,1,1,1,[],[],a,b,d,tau)) == {1,2}
    assert set(paired_rectangles(2,1,1,1,[],[],a,b)) == {1,2}
    # Exhaust every nonempty subset of the four paired outcomes, for two occurrences.
    subsets = [tuple(i//2-i%2 for i in range(4) if bits & (1<<i)) for bits in range(1,16)]
    count = 0
    for left,right in product(subsets,repeat=2):
        attainable={x+y for x,y in product(left,right)}
        assert min(attainable)==min(left)+min(right) and max(attainable)==max(left)+max(right)
        for value in left:
            revealed={value+y for y in right}
            assert min(revealed)==min(attainable)+value-min(left)
            assert max(revealed)==max(attainable)+value-max(left)
        count += 1
    return count


def check_large_indices():
    b = [[0,0,1,1]]
    large = np.int64(2**62)
    for engine in ("exact","rounded"):
        if engine=="rounded":
            result=solve(2,1,1,1,b,[100],b,[[1,0,2,1]],100,(large,large))
        else:
            result=paired_rectangles(2,1,1,1,b,[1],b,[[1,0,2,1]],large,large)
        assert set(result)=={2}
    try:
        solve(np.int64(2**62),np.int64(4),1,1,[],[],[],[],0,(1,2))
    except ValueError as exc:
        assert "Unsupported" in str(exc)
    else:
        raise AssertionError("Oversized area was silently accepted")
    f = np.array([[0,0,1,1]]*64+[[1,0,2,1]])
    m, c = atoms(f,np.array([[0,0,2,1]]),2,1)
    assert c.tolist()==[1,1] and np.array_equal(m[0],m[63])
    assert np.array_equal(m[64],1-m[0]) and np.all(m[65]==1)
    for n in (0,1,63,64,70):
        q = np.zeros((60,15,n))
        if n:
            q[0,0,0]=q[0,0,n-1]=1.
        for _,_,mask,_,bank in solve_oracle(q,.5,(1,)):
            expected=0 if n==0 else 1 | (1<<(n-1))
            assert mask==bank==expected
    for bad in ({"type":"witness","v":[2]}, {"type":"infeasible","v":[0]}):
        try:
            checked(bad,np.array([[1]]),np.array([1]),np.array([1]))
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid certificate was accepted")


def check_selection():
    # All lists use a fixed score/ID order. Four windows own two candidates each.
    raw=np.array([[0,0,3,3],[0,0,3,3],[4,0,7,3],[4,0,7,3],
                  [0,0,2,3],[1,0,3,3],[10,0,12,2],[4,0,6,3]])
    owners=np.arange(len(raw))//2
    orders=(np.arange(8),np.array([4,6,1,5,0,3,7,2]))
    total=0
    for order, k, cut in product(orders,(2,4,6),(.45,.7,1.)):
        full=nms_fill(raw,order,[],cut,k)
        for bits in range(16):
            keep=[i for i in order if bits & (1<<int(owners[i]))]
            if len(keep)<k:
                continue
            subset=nms_fill(raw,np.asarray(keep),[],cut,k)
            for j in range(1,k+1):
                retained=all(int(i) in keep for i in full[:j])
                assert np.array_equal(full[:j],subset[:j])==retained
                total += 1
    rng=np.random.default_rng(815)
    budget_checks=0
    for _ in range(30):
        matrix=rng.integers(0,8,size=(6,4))
        order=facility(matrix.astype(float))
        def utility(ids):
            return sum(map(int,matrix[list(ids)].max(axis=0)))
        for k in range(1,5):
            best=max(utility(ids) for ids in combinations(range(6),k))
            greedy=utility(order[:k])
            assert greedy*k**k >= (k**k-(k-1)**k)*best
            budget_checks+=1
    return total,budget_checks


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    bins,ties=check_rounding()
    gaps=check_gap()
    check_large_indices()
    prefixes,greedy=check_selection()
    print(json.dumps(dict(rounding_bins=bins,half_ties=ties,two_occurrence_products=gaps,
                          masked_prefix_tests=prefixes,integer_greedy_bounds=greedy)))

