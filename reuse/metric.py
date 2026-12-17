"""Adapt the Jaccard triangle bounds to rounded references and known target area."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from results import write,pairs,bounds,stop
import sys,json

def levels(f,boxes):
    n=len(f['targets'])
    if not boxes or not n:return [(0,0)]*n
    s=np.array([t['area'] for t in f['targets']],dtype=np.int64)[:,None]
    p=np.asarray(boxes,dtype=np.int64)
    size=lambda r:np.prod(r[:,2:]-r[:,:2],axis=1)
    g=size(p)[None,:]
    lo=np.maximum(0,(s+g-f['width']*f['height'])*20//(f['width']*f['height'])-9)
    hi=np.minimum(10,np.maximum(0,20*np.minimum(s,g)//np.maximum(s,g)-9))
    if f['anchors']:
        a=np.array(f['anchors'],dtype=np.int64)
        I=np.prod(np.maximum(0,np.minimum(p[None,:,2:],a[:,None,2:])-np.maximum(p[None,:,:2],a[:,None,:2])),axis=2)
        U=size(a)[:,None]+g-I
        z=np.array([t['values'] for t in f['targets']],dtype=np.int64)[:,:,None]
        L=np.maximum(0,2*z-1);H=np.minimum(200,2*z+1)
        # Scale the similarity bounds by 200U, floor after multiplying by 20.
        low=(L-200)*U+200*I
        high=200*U-np.maximum(0,np.maximum(L*U-200*I,200*I-H*U))
        lo=np.maximum(lo,(low//(10*U)-9).max(axis=1))
        hi=np.minimum(hi,np.maximum(0,high//(10*U)-9).min(axis=1))
    assert np.all(lo<=hi)
    return list(zip(lo.max(axis=1).tolist(),hi.max(axis=1).tolist()))

def calc(d):
    groups=defaultdict(list)
    with (d/'states').open() as st,(d/'replies.dat').open() as ans:
        for f,q in zip(json.loads((d/'record.json').read_text()),json.loads((d/'queries.json').read_text()),strict=True):
            assert f['key']==q['key']
            for interval in zip(*(levels(f,q[k]) for k in ('A','B1','B2')),strict=True):
                y=list(map(int,next(ans).split()))
                for k in (1,2):
                    p=tuple((a,b) for a,b,*_ in pairs(next(st)))
                    assert all(interval[0][0]<=a<=interval[0][1] and interval[k][0]<=b<=interval[k][1] for a,b in p)
                    assert (y[0],y[k]) in p
                    metric=(interval[0][0]-interval[k][1],interval[0][1]-interval[k][0])
                    groups[f['sequence'],k].append(((metric,*bounds(p)[0]),y[0]-y[k]))
        assert not ans.read() and not st.read()
    for (name,k),group in groups.items():
        out=dict(video=name,k=k)
        ord0=sorted(range(len(group)),key=lambda i:group[i][0][2][0]-group[i][0][2][1])
        for j,m in enumerate(['metric','separate','marginal','common']):
            bd=[r[j] for r,y in group];truth=[y for r,y in group]
            ow=sorted(range(len(group)),key=lambda i:bd[i][0]-bd[i][1])
            out[m+'_matched']=stop(bd,truth,ord0)
            out[m+'_own']=stop(bd,truth,ow)
            out[m+'_width']=sum(b-a for a,b in bd)
        yield out
if __name__=='__main__':
    d=Path(sys.argv[1])
    write(calc(d),d/'metric.csv')

