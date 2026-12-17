"""Owner step only. Compute count responses after signing the public-side output."""
from pathlib import Path
import json,sys
from public import rows
def count(rect,boxes):
    x,y,r,b=rect
    best=0
    for u,v,p,q in boxes:
        i=max(0,min(r,p)-max(u,x))*max(0,min(b,q)-max(v,y))
        union=(r-x)*(b-y)+(p-u)*(q-v)-i
        best=max(best,min(10,(20*i)//union-9))
    return best
def replies(root):
    gt=json.loads((root/'private.json').read_text())
    for (f,q,t,j),g in zip(rows(root),gt,strict=True):
        assert (g[2]-g[0])*(g[3]-g[1])==t['area']
        yield [count(g,q[k]) for k in ('A','B1','B2')]
if __name__=='__main__':
    root=Path(sys.argv[1])
    with (root/'replies.dat').open('w',newline='\n') as h:
        for response in replies(root):print(*response,file=h)
