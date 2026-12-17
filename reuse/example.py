"""Find the first short example where the pair and threshold controls leave a wrong count."""
from pathlib import Path
import json,sys
from public import rows
def examples(d):
    with (d/'triples').open() as st:
        for i,((f,q,t,j),(s,past),line) in enumerate(zip(rows(d),json.loads((d/'log.json').read_text()),st,strict=True)):
            if not past: continue
            a,b=past
            raw=list(map(int,line.split()))
            T=list(zip(raw[::7],raw[1::7],raw[2::7],strict=True))
            if len(T)>12:continue
            u={z for x,y,z in T if x==a}
            v={z for x,y,z in T if y==b}
            r={z for x,y,z in T if x==a and y==b}
            bins=[{(x>=k,y>=k,z>=k) for x,y,z in T} for k in range(1,11)]
            g={z for z in u&v if all((a>=k,b>=k,z>=k) in bins[k-1] for k in range(1,11))}
            if len(r)==1 and len(g)>1 and a in g and a not in r:
                yield dict(i=i,frame=f['key'],j=j,record=t,counts=past,options=sorted(g),true=sorted(r),states=[raw[j:j+7] for j in range(0,len(raw),7)])
if __name__=='__main__':
    d=Path(sys.argv[1])
    v=min(examples(d),key=lambda x:len(x['states']))
    print(json.dumps(v,sort_keys=True))
