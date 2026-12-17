"""Finite test of the sharp projection control (all nonempty subsets of two cubes)."""
from itertools import product,combinations

def project(T):
    pairs=[{(x[i],x[j]) for x in T} for i,j in combinations(range(3),2)]
    masks=[{tuple(v>=j for v in x) for x in T} for j in [1,2]]
    return pairs,masks
def closure(T,pool):
    ((ab,ac,bc),levels)=project(T)
    return {(a,b,c) for a,b,c in pool if (a,b) in ab and (a,c) in ac and (b,c) in bc and
            all((a>=j,b>=j,c>=j) in lev for j,lev in enumerate(levels,1))}
def test():
    strict=n=0
    for cube in (list(product([0,1],[0,1],[0,1])),list(product([0,1],[0,1],[1,2]))):
        for subset in range(1,1<<len(cube)):
            T={v for i,v in enumerate(cube) if subset>>i&1}
            U=closure(T,cube)
            assert T<=U and project(T)==project(U)
            for x in cube:
                assert (x in U)==(project(T|{x})==project(T))
            n+=1;strict+=int(T!=U)
    print(n,'projection tests,',strict,'strict enlargements.')
if __name__=='__main__':test()
