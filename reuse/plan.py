"""Plan second-comparison requests. No owner answers except the saved history.
Input is a triple witness file; output consists of ordered requests and initial bounds.
"""
import sys,json
from pathlib import Path
from collections import defaultdict

def build(source,log,method):
    groups=defaultdict(list)
    for i,(row,entry) in enumerate(zip(source,log,strict=True)):
        seq,past=entry; raw=list(map(int,row.split()))
        T=list(zip(raw[::7],raw[1::7],raw[2::7],strict=True))
        gaps=[a-c for a,b,c in T]; l=min(gaps);u=max(gaps)
        lo,hi=l,u
        if past is not None and method!='fresh':
            x,y=past
            assert any(a==x and b==y for a,b,c in T)
            c1={c for a,b,c in T if a==x}
            if method=='A':allowed=c1
            elif method=='pair':allowed=c1&{c for a,b,c in T if b==y}
            elif method=='joint':allowed={c for a,b,c in T if a==x and b==y}
            else:raise ValueError(method)
            lo,hi=x-max(allowed),x-min(allowed)
        groups[seq].append((l-u,i,lo,hi))
    plans={}
    for s,values in groups.items():
        L=sum(v[2] for v in values);U=sum(v[3] for v in values)
        plans[s]=[L,U,[(i,l,u) for _,i,l,u in sorted(values) if l<u]]
    return plans
if __name__=='__main__':
    source,log,method,out=sys.argv[1:]
    with open(source) as fp:
        p=build(fp,json.loads(Path(log).read_text()),method)
    Path(out).write_text(json.dumps(p,separators=(',',':')))
