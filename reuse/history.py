"""Re-use a saved count pair and measure the remaining checks for the next comparison."""
from results import check,pairs,count,stop,oracle,write
from public import rows
from pathlib import Path
from collections import defaultdict
import sys
def verify(d):
    groups=defaultdict(list);n=0
    with (d/'states').open() as st,(d/'triples').open() as tt,(d/'masks').open() as mm,(d/'replies.dat').open() as an:
        for (f,q,t,j),line,m,answer in zip(rows(d),tt,mm,an,strict=True):
            raw=list(map(int,line.split()))
            assert raw and len(raw)%7==0
            T=[tuple(raw[i:i+3]) for i in range(0,len(raw),7)]
            assert [121*a+11*b+c for a,b,c in T]==list(map(int,m.split()))
            for i,abc in enumerate(T):
                rect=raw[i*7+3:i*7+7];check(f,t,rect)
                assert abc==tuple(count(rect,q[k]) for k in ('A','B1','B2'))
            for k in (1,2):
                assert {(v[0],v[k]) for v in T}=={(a,b) for a,b,*_ in pairs(next(st))}
            z=tuple(map(int,answer.split()))
            assert z in T
            n+=len(T)
            groups[f['sequence']].append((T,z))
        assert not st.read()
    print('Triple witnesses',n)
    return groups

def rng(d):
    a=list(d);return min(a),max(a)
def order(bd):return sorted(range(len(bd)),key=lambda i:bd[i][0]-bd[i][1])
def summary(groups,archive=False):
    for seq,group in groups.items():
        for old,new in [(1,2),(2,1)]:
            # The first order is computed without answers. Stop at the first strict comparison or exact tie.
            first=[rng(v[0]-v[old] for v in T) for T,z in group]
            if archive and old==2:continue
            ordering=first
            if archive:
                from results import bounds
                ordering=[bounds(tuple(sorted({(v[0],v[old]) for v in T})))[0][1] for T,z in group]
            perm=[i for i in order(ordering) if first[i][0]<first[i][1]]
            first_checks=stop(first,[z[0]-z[old] for T,z in group],perm)
            second=[rng(v[0]-v[new] for v in T) for T,z in group]
            fixed_order=order(second)
            answers=[z[0]-z[new] for T,z in group]
            for stage,kept in [('checked',set(perm[:first_checks])),('all',set(range(len(group))))]:
                data=[second,[],[],[]]
                strict=[0]*3
                for i,(T,z) in enumerate(group):
                    if i in kept:
                        a,b=z[0],z[old]
                        ca={v[new] for v in T if v[0]==a}
                        cb={v[new] for v in T if v[old]==b}
                        cc={v[new] for v in T if v[0]==a and v[old]==b}
                        assert z[new] in cc and cc<=ca&cb
                        for dest,possible in zip(data[1:],(ca,ca&cb,cc)):
                            dest.append(rng(a-c for c in possible))
                    else:
                        for dest in data[1:]:dest.append(second[i])
                    for j in range(3):
                        x,y=data[j][i];l,u=data[j+1][i]
                        assert x<=l<=answers[i]<=u<=y
                        strict[j]+=int(u-l<y-x)
                result=dict(sequence=seq,earlier=old,stage=stage,N=len(group),retained=len(kept))
                checks=[]
                for name,bd in zip(('fresh','A','pair','joint'),data):
                    q=stop(bd,answers,fixed_order)
                    own=stop(bd,answers,order(bd))
                    checks.append(q)
                    result.update({name+'_checks':q,name+'_width':sum(y-x for x,y in bd),name+'_own':own,
                                   name+'_least':oracle(bd,answers)})
                assert checks==sorted(checks,reverse=True)
                result.update(zip(('A_strict','pair_strict','joint_strict'),strict))
                yield result
if __name__=='__main__':
    d=Path(sys.argv[1])
    write(summary(verify(d)),d/'history.csv')
