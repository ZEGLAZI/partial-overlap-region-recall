"""List attainable hit decisions of two proposal lists on one shared, partially recorded box."""
import argparse
import json
from math import gcd
from pathlib import Path
import numpy as np
from rectangle_geometry import area,common,feasible_bands,hit_mask


def interval_masks(boxes,cut,w,h,height,lo,hi):
    """Y origins that always hit or can hit somewhere over this interval of x origins."""
    def horizontal(x):
        return np.maximum(0,np.minimum(x+w,boxes[:,2])-np.maximum(x,boxes[:,0]))
    worst=np.minimum(horizontal(lo),horizontal(hi))
    best=horizontal(np.clip(boxes[:,0],lo,hi))
    return (hit_mask(boxes,cut,worst,h,height-h),hit_mask(boxes,cut,best,h,height-h))


def attain(outcomes,w,h,height,lo,hi,ys,queries,possible):
    """Subdivide x only while an as-yet-unseen decision pair can occur."""
    pending=possible-outcomes.keys()
    if not pending or not ys:
        return
    bands=[interval_masks(boxes,cut,w,h,height,lo,hi) for boxes,cut in queries]
    for code in tuple(pending):
        upper=ys
        lower=ys
        for bit,(always,sometimes) in zip((2,1),bands):
            if code&bit:
                upper&=sometimes
                lower&=always
            else:
                upper&=~always
                lower&=~sometimes
        if not upper:
            pending.remove(code)
        elif lower:
            y=(lower&-lower).bit_length()-1
            outcomes[code]=(lo,y,lo+w,y+h)
            pending.remove(code)
    if pending:
        assert lo<hi
        mid=(lo+hi)//2
        attain(outcomes,w,h,height,lo,mid,ys,queries,pending)
        attain(outcomes,w,h,height,mid+1,hi,ys,queries,pending)


def decision_codes(g,lists,p,q):
    s=int(area(g))
    hits=[]
    for boxes in lists:
        v=common(boxes,np.array([g]))[:,0]
        hits.append(bool(((p+q)*v>=p*(area(boxes)+s)).any()))
    return 2*hits[0]+hits[1]


def paired_rectangles(width,height,side,s,anchors,measured,first,second,p=1,q=2):
    """Return one integer rectangle per attainable pair. Code 2 means first-only, 1 second-only."""
    scalars=(side,s,width,height,p,q)
    if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) for v in scalars):
        raise ValueError('Dimensions, area and threshold numerator and denominator must be integers')
    side,s,width,height,p,q=map(int,scalars)
    if min(width,height,side,s,p,q)<=0 or p>q:
        raise ValueError('Positive dimensions, area and IoU threshold in (0,1] are required')
    divisor = gcd(p, q)
    p, q = p // divisor, q // divisor
    if (p+q)*2*width*height>np.iinfo(np.int64).max or s>width*height:
        raise ValueError('The record exceeds the image or the supported integer range')
    def integers(value):
        a=np.asarray(value)
        if a.size and (not np.issubdtype(a.dtype,np.integer) or (a<0).any()
                       or int(a.max())>np.iinfo(np.int64).max):
            raise ValueError('Coordinates and overlaps must be nonnegative signed-64-bit integers')
        return a.astype(np.int64)
    def boxes(value):
        b=integers(value)
        if not b.size:
            return b.reshape(0,4)
        if b.ndim!=2 or b.shape[1]!=4:
            raise ValueError('Each box must supply four pixel edges')
        if ((b[:,2:]<=b[:,:2]).any() or (b[:,2:]>[width,height]).any()):
            raise ValueError('Expected positive-area boxes inside the image')
        return b
    anchors,first,second=map(boxes,(anchors,first,second))
    measured=integers(measured).reshape(-1)
    if len(anchors)!=len(measured) or (measured>np.minimum(area(anchors),s)).any():
        raise ValueError('Invalid anchor measurements')
    lists=(first,second)
    queries=[(b,(p*(area(b)+s)+p+q-1)//(p+q)) for b in lists]
    possible=set(range(4))
    if not len(first): possible&={0,1}
    if not len(second): possible&={0,2}
    outcomes={}
    for w in range(side,min(width,s//side)+1):
        if s%w: continue
        h=s//w
        if h<side or h>height: continue
        for lo,hi,ys in feasible_bands(anchors,measured,w,h,width,height):
            attain(outcomes,w,h,height,lo,hi,ys,queries,possible)
            if set(outcomes)==possible: break
        if set(outcomes)==possible: break
    if not outcomes:
        raise ValueError('The record admits no rectangle')
    for code,box in outcomes.items():
        g=np.array(box,dtype=np.int64)
        assert area(g)==s and np.array_equal(common(anchors,g[None,:])[:,0],measured)
        assert code==decision_codes(g,lists,p,q)
    return outcomes


def evaluate_record(record):
    a=paired_rectangles(record['width'],record['height'],record['min_side'],record['target_area'],
                        record['anchors'],record['intersection_counts'],record['first_list'],
                        record['second_list'],*record['iou_fraction'])
    differences=[(code//2)-(code%2) for code in a]
    return dict(attainable=[dict(first_hit=bool(code&2),second_hit=bool(code&1),
                          witness=list(map(int,a[code]))) for code in sorted(a)],
                minimum_difference=min(differences),maximum_difference=max(differences))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record',type=Path)
    result=evaluate_record(json.loads(parser.parse_args().record.read_text('utf8')))
    print(json.dumps(result,indent=2))
