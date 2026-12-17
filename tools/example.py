"""Two geometrically realizable collections with identical summaries (Proposition 4)."""
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reuse'))
from projections import project, closure

def main():
    cube = list(product((0,1),(0,1),(1,2)))
    relations = [{(a,b,1+(a+b+e)%2) for a,b in product((0,1), repeat=2)} for e in (0,1)]
    assert project(relations[0]) == project(relations[1])
    def possible(t):
        return sorted(c for a,b,c in t if (a,b)==(0,0))
    for k,t in enumerate(relations):
        dt, d = possible(closure(t,cube)), possible(t)
        assert dt == [1,2] and d == [k+1]
        print(f'Example {k+1} given A = B = 0. Pair and threshold summaries: {dt}. Joint counts: {d}.')

if __name__=='__main__':
    main()
