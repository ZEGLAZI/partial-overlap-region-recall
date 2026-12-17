"""Recompute all rows, with exact integer operations and serialized tie order."""
import csv,sys,json
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache
from itertools import product
from public import rows
from reply import count
HERE=Path(__file__).resolve().parent
def check(f,t,box):
    x,y,r,b=box;s=t['area']
    assert 0<=x<r<=f['width'] and 0<=y<b<=f['height'] and (r-x)*(b-y)==s
    for (u,v,p,q),z in zip(f['anchors'],t['values'],strict=True):
        i=max(0,min(r,p)-max(u,x))*max(0,min(b,q)-max(v,y))
        den=s+(p-u)*(q-v)-i
        assert (200*i+den)//(2*den)==z

def pairs(raw):
    x=list(map(int,raw.split()))
    assert x and len(x)%6==0
    return [x[i:i+6] for i in range(0,len(x),6)]

@lru_cache(maxsize=60000)
def bounds(p):
    A,B=[set(t) for t in zip(*p)]
    masks=[{(a>=j,b>=j) for a,b in p} for j in range(1,11)]
    M=[(a,b) for a,b in product(A,B) if all((a>=j,b>=j) in masks[j-1] for j in range(1,11))]
    assert set(p)<=set(M)
    def rng(d):return min(d),max(d)
    def row(func):
        a,b=[set(map(func,z)) for z in [A,B]]
        sep=(min(a)-max(b),max(a)-min(b))
        marginal,common=[rng([func(i)-func(j) for i,j in z]) for z in (M,p)]
        assert sep[0]<=marginal[0]<=common[0]<=common[1]<=marginal[1]<=sep[1]
        return sep,marginal,common
    return row(int),row(lambda z:int(z>=1)),row(lambda z:int(z>=5))

def stop(bd,ans,order):
    l=sum(x for x,y in bd);u=sum(y for x,y in bd);checks=0
    for i in order:
        if l>0 or u<0 or l==u:break
        x,y=bd[i]
        if x==y:continue
        l+=ans[i]-x;u+=ans[i]-y;checks+=1
    assert (l>0 or u<0 or l==u) and l<=sum(ans)<=u
    return checks
def oracle(bd,ans):
    v=sum(ans)
    if v==0:return sum(lo!=hi for lo,hi in bd)
    margin=sum(x if v>0 else -y for x,y in bd)
    gain=sorted((c-x if v>0 else y-c for (x,y),c in zip(bd,ans)),reverse=True)
    for i,g in enumerate(gain):
        if margin>0:return i
        margin+=g
    assert margin>0
    return len(gain)

def tabulate(group):
    for (s,k),values in group.items():
        for m,metric in enumerate(['avg','50','70']):
            ans=[a-b if m==0 else int(a>=(1 if m==1 else 5))-int(b>=(1 if m==1 else 5)) for p,a,b in values]
            bd=[[bounds(p)[m][j] for p,_,_ in values] for j in range(3)]
            orders=[sorted(range(len(ans)),key=lambda i:z[i][0]-z[i][1]) for z in bd]
            row=dict(sequence=s,list=k,metric=metric,N=len(ans),direct=sum(ans))
            for j,label in enumerate(['sep','marg','common']):
                z=bd[j];low=sum(x for x,y in z);high=sum(y for x,y in z)
                assert all(x<=a<=y for (x,y),a in zip(z,ans))
                info=dict(L=low,U=high,fixed=sum(x==y for x,y in z),matched=stop(z,ans,orders[1]),
                          own=stop(z,ans,orders[j]),file=stop(z,ans,range(len(z))),least=oracle(z,ans))
                assert info['least']<=min(info['file'],info['own'],info['matched'])
                row.update({label+'_'+c:v for c,v in info.items()})
            assert row['common_matched']<=row['marg_matched']<=row['sep_matched']
            yield row

def verify(folder,full=True):
    group=defaultdict(list);n=0
    with (folder/'states').open() as st,(folder/'replies.dat').open() as gt:
        for (f,q,t,j),a in zip(rows(folder),gt,strict=True):
            left,b1,b2=map(int,a.split())
            for k,b in [('B1',b1),('B2',b2)]:
                raw=pairs(next(st));p=tuple((u,v) for u,v,*_ in raw)
                assert sorted(set(p))==list(p) and (left,b) in p
                n+=len(raw)
                if full:
                    for u,v,*box in raw:
                        check(f,t,box)
                        assert count(box,q['A'])==u and count(box,q[k])==v
                group[f['sequence'],k].append((p,left,b))
        assert not st.read()
    print('Witness rectangles:',n)
    return group
def write(rows_,path):
    rr=list(rows_)
    with path.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
if __name__=='__main__':
    p=Path(sys.argv[1])
    write(tabulate(verify(p)),p/'results.csv')
