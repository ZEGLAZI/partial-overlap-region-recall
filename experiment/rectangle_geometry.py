"""Integer intersection areas and compatible-origin bit sets for clipped image rectangles."""
import numpy as np

def area(rect):
    a=np.asarray(rect,dtype=np.int64)
    return (a[...,2]-a[...,0])*(a[...,3]-a[...,1])


def common(a,b):
    a=np.asarray(a,dtype=np.int64)
    b=np.asarray(b,dtype=np.int64)
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    return wh[...,0]*wh[...,1]


def vertical_mask(bottom,top,height,minimum,limit):
    """Bit y is set when vertical overlap at integer origin y is at least minimum."""
    if minimum<=0:
        return (1<<(limit+1))-1
    if minimum>min(height,top-bottom):
        return 0
    lo=max(0,bottom+minimum-height)
    hi=min(limit,top-minimum)
    return (((1<<(hi-lo+1))-1)<<lo) if lo<=hi else 0


def feasible_bands(full,measured,w,h,width,height):
    """Emit disjoint x intervals, each with a bit set of all compatible y origins."""
    pos=measured>0
    if np.any(measured>np.minimum(w,full[:,2]-full[:,0])*np.minimum(h,full[:,3]-full[:,1])):
        return
    xmax=width-w
    xmin=0
    if pos.any():
        xmin=max(0,int(full[pos,0].max())-w+1)
        xmax=min(xmax,int(full[pos,2].min())-1)
    if xmin>xmax: return
    xs=np.arange(xmin,xmax+1)
    dx=np.maximum(0,np.minimum(xs[:,None]+w,full[:,2])-np.maximum(xs[:,None],full[:,0]))
    den=np.maximum(dx,1)
    need=np.where(dx==0,-1,measured//den)
    good=((dx[:,pos]>0)&(measured[pos]%den[:,pos]==0)&
          (need[:,pos]<=np.minimum(h,full[pos,3]-full[pos,1]))).all(axis=1)
    xs=xs[good];need=need[good]
    if not len(xs): return
    changed=(np.diff(xs)!=1)|(need[1:]!=need[:-1]).any(axis=1)
    edges=np.r_[0,np.flatnonzero(changed)+1,len(xs)]
    cache={};limit=height-h;all_y=(1<<(limit+1))-1
    for a,z in zip(edges,edges[1:]):
        ys=all_y
        for j in np.flatnonzero(need[a]>=0):
            n=int(need[a,j]);key=(j,n)
            if key not in cache:
                l,u=map(int,full[j,[1,3]])
                cache[key]=vertical_mask(l,u,h,n,limit)&~vertical_mask(l,u,h,n+1,limit)
            ys&=cache[key]
            if not ys: break
        if ys: yield int(xs[a]),int(xs[z-1]),ys

def hit_mask(boxes,cut,dx,h,limit):
    ok=(dx>0)&(dx*np.minimum(h,boxes[:,3]-boxes[:,1])>=cut)
    mask=0
    for j in np.flatnonzero(ok):
        n=int((cut[j]+dx[j]-1)//dx[j])
        mask|=vertical_mask(int(boxes[j,1]),int(boxes[j,3]),h,n,limit)
    return mask
