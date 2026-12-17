"""Small-image tests by independent enumeration; call with the directory of executables."""
from itertools import product
from pathlib import Path
import random,subprocess,sys
from reply import count
from results import pairs

def area(g):return (g[2]-g[0])*(g[3]-g[1])
def z(g,b):
    i=max(0,min(g[2],b[2])-max(g[0],b[0]))*max(0,min(g[3],b[3])-max(g[1],b[1]))
    u=area(g)+area(b)-i
    return (200*i+u)//(2*u)
def tiny():
    rng=random.Random(2361)
    for i in range(1000):
        w,h=rng.randint(1,8),rng.randint(1,7)
        allg=[(x,y,r,b) for x,y,r,b in product(range(w),range(h),range(1,w+1),range(1,h+1)) if x<r and y<b]
        g=rng.choice(allg)
        an=rng.choices(allg,k=rng.randrange(5))
        v=[z(g,b) for b in an]
        if i%10==0:an.extend([g,g]);v.extend([0,100])
        q=[rng.choices(allg,k=rng.randrange(6)) for _ in range(3)]
        expected={tuple(count(t,p) for p in q) for t in allg if area(t)==area(g) and [z(t,b) for b in an]==v}
        yield w,h,area(g),an,v,q,expected
    for m in (1,2,3):
        # First m members of the 10/20,...,19/20 grid, 2 previously used lists.
        triples=set(product(range(m+1),range(m+1),[0,m]))
        yield construct(triples)
    for parity in [0,1]:
        yield construct({(i,j,1+(parity+i+j)%2) for i in [0,1] for j in [0,1]})
def construct(triples):
    an=[];q=[[],[],[]]
    for n,t in enumerate(sorted(triples)):
        x=21*n
        if n:an.append([x-1,0,x,2])
        for lst,nr in zip(q,t):
            if nr:lst.append([x,0,x+9+nr,2])
    return x+20,2,40,an,[0]*len(an),q,triples
def verify(d):
    data=[];expected=[]
    for w,h,s,an,v,lists,exp in tiny():
        nums=[w,h,s,len(an),*map(len,lists)]
        for box,a in zip(an,v):nums.extend([*box,a])
        for p in lists:
            for b in p:nums.extend(b)
        data.append(' '.join(map(str,nums))+'\n');expected.append(exp)
    def run(name):return subprocess.check_output([d/name],input=''.join(data),text=True).splitlines()
    st=iter(run('pairs'))
    for t,b,m in zip(expected,run('triple'),run('sweep'),strict=True):
        x=list(map(int,b.split()))
        assert sorted(t)==list(zip(x[::7],x[1::7],x[2::7],strict=True))
        assert [121*a+11*b+c for a,b,c in sorted(t)]==list(map(int,m.split()))
        for i in (1,2):
            row=next(st)
            assert {(v[0],v[i]) for v in t}==({(a,b) for a,b,*_ in pairs(row)} if row else set())
    assert next(st,None) is None
    print(len(expected),'cases verified, including',expected.count(set()),'inconsistent records.')
if __name__=='__main__':verify(Path(sys.argv[1]).resolve())
