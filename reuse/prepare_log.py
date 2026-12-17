"""Regenerate exactly the requested (A,B1) pairs from the first evaluation."""
from pathlib import Path
from public import rows
from results import pairs,bounds
from collections import defaultdict
import json,sys
def produce(src,archived=False):
    data=defaultdict(list);log=[]
    with (src/'states').open() as st:
        for i,(f,q,t,j) in enumerate(rows(src)):
            p=tuple((a,b) for a,b,*_ in pairs(next(st)));next(st)
            l,u=bounds(p)[0][2]
            x,y=bounds(p)[0][1] if archived else (l,u)
            data[f['sequence']].append((x-y,i,l,u))
            log.append([f['sequence'],None])
        assert not st.read()
    owner=(src/'replies.dat').read_text().splitlines()
    for seq,group in data.items():
        L=sum(v[2] for v in group);U=sum(v[3] for v in group)
        for _,i,l,u in sorted(group):
            if L>0 or U<0 or L==U:break
            if l==u:continue
            a,b=map(int,owner[i].split()[:2])
            L+=a-b-l;U+=a-b-u
            log[i][1]=[a,b]
        assert L>0 or U<0 or L==U
    return log
if __name__=='__main__':
    src=Path(sys.argv[1])
    log=produce(src,len(sys.argv)>2)
    (src/'log.json').write_bytes((json.dumps(log,separators=(',',':'))+'\n').encode())
