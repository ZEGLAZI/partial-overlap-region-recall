"""Matched tie permutations. Disjoint seeds per panel, no sampling of new observations."""
from pathlib import Path
import numpy as np
from results import write,oracle
from public import rows
from collections import defaultdict
import sys,json

def costs(order,lo,hi,y):
    # After k checks, lower = sum lo + sum(y-lo)[prefix], analogously for upper.
    gain=y-lo if y.sum()>0 else hi-y
    cut=-lo.sum() if y.sum()>0 else hi.sum()
    if y.sum()==0:return np.full(len(order),np.count_nonzero(lo!=hi))
    if cut<0:return np.zeros(len(order),dtype=int)
    at=(np.cumsum(gain[order],axis=1)<=cut).sum(axis=1)
    return (lo!=hi)[order].cumsum(axis=1)[np.arange(len(order)),at]
def run(d,seed):
    data=defaultdict(list)
    with (d/'triples').open() as st,(d/'replies.dat').open() as replies:
        for (seq,saved),line,reply in zip(json.loads((d/'log.json').read_text()),st,replies,strict=True):
            raw=list(map(int,line.split()))
            T=list(zip(raw[::7],raw[1::7],raw[2::7],strict=True))
            a,b,c=map(int,reply.split())
            gaps=[x-z for x,y,z in T]
            l=min(gaps);u=max(gaps)
            if saved is not None:
                assert saved==[a,b]
                pr={z for x,y,z in T if x==a}&{z for x,y,z in T if y==b}
                # Additional relaxation: all thresholdwise triples and every exact pair.
                bins=[{(x>=j,y>=j,z>=j) for x,y,z in T} for j in range(1,11)]
                bridge={z for z in pr if all((a>=j,b>=j,z>=j) in bins[j-1] for j in range(1,11))}
                joint={z for x,y,z in T if (x,y)==(a,b)}
                assert c in joint and joint<=bridge<=pr
                pts=[(a-max(r),a-min(r)) for r in (pr,bridge,joint)]
            else:pts=[(l,u)]*3
            data[seq].append([l-u,a-c,*[x for p in pts for x in p]])
    for idx,(seq,z) in enumerate(data.items()):
        arr=np.array(z,dtype=np.int32);w,y=arr[:,:2].T
        r=np.random.Generator(np.random.PCG64(seed+idx))
        fixed=np.argsort(w,kind='stable')[None,:]
        stats=[]
        for _ in range(20):
            tie=np.argsort(r.random((50,len(z))),axis=1)
            order=np.take_along_axis(tie,np.argsort(w[tie],axis=1,kind='stable'),axis=1)
            stats.append(np.stack([costs(order,arr[:,j],arr[:,j+1],y) for j in [2,4,6]],axis=1))
        totals=np.vstack(stats)
        assert np.all(totals[:,0]>=totals[:,1]) and np.all(totals[:,1]>=totals[:,2])
        row=dict(sequence=seq,actual=int(y.sum()),N=len(z))
        for i,k in enumerate(['pair','bridge','joint']):
            lo=arr[:,2+2*i];hi=arr[:,3+2*i]
            row[k+'_fixed']=int(costs(fixed,lo,hi,y)[0])
            row[k+'_native']=int(costs(np.argsort(lo-hi,kind='stable')[None,:],lo,hi,y)[0])
            row[k+'_oracle']=int(oracle(list(zip(lo.tolist(),hi.tolist())),y.tolist()))
            row[k+'_width']=int(sum((hi-lo).tolist()))
            row[k+'_median']=float(np.median(totals[:,i]))
        for i,k in enumerate(['pair','bridge']):
            savings=totals[:,i]-totals[:,2]
            row[k+'_wins']=int((savings>0).sum())
            row[k+'_diff_median']=float(np.median(savings))
            row[k+'_diff05']=int(sorted(savings)[49])
            row[k+'_diff95']=int(sorted(savings)[949])
        yield row
if __name__=='__main__':
    d=Path(sys.argv[1])
    write(run(d,int(sys.argv[2])),d/'ties.csv')
