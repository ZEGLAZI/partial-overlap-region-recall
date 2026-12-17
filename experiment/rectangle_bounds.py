"""Resolve the remaining region decisions by exact feasibility over integer rectangles."""
import argparse
from pathlib import Path
import numpy as np

from analyse import csv_out,read,tex_out,LABEL,PANELS
from overlap_bounds import area,bounds,common,reached
from prefix_schedule import ROOT,saved_lists
from selection import padded


THRESHOLDS=((1,2),(7,10))


from rectangle_geometry import vertical_mask


def resolve(full,reduced,size,measured,queries,width=1280,height=1282,min_side=1):
    """Check all compatible origins using bit sets of vertical positions for each x."""
    examples={t:{} for t in queries}
    positive=measured>0
    r_area=area(reduced)
    for w in range(min_side,min(width,size//min_side)+1):
        if size%w:
            continue
        h=size//w
        if h>height or h<min_side:
            continue
        dimension_bound=np.minimum(w,reduced[:,2]-reduced[:,0])*np.minimum(h,reduced[:,3]-reduced[:,1])
        possible={t:(t[0]+t[1])*dimension_bound>=t[0]*(r_area+size) for t in queries}
        if all((True in examples[t] or not possible[t].any()) and False in examples[t] for t in queries):
            continue
        xs=np.arange(width-w+1,dtype=np.int64)
        horiz=np.maximum(0,np.minimum(xs[:,None]+w,full[:,2])-np.maximum(xs[:,None],full[:,0]))
        divisor=np.maximum(horiz,1)
        # A horizontal overlap of zero with a zero-count anchor imposes no y condition.
        need=np.where(horiz==0,-1,measured//divisor)
        good=((horiz[:,positive]>0)&(measured[positive]%divisor[:,positive]==0)&
              (need[:,positive]<=np.minimum(h,full[positive,3]-full[positive,1]))).all(axis=1)
        if not good.any():
            continue
        xs=xs[good]
        requirement,inverse=np.unique(need[good],axis=0,return_inverse=True)
        limit=height-h
        all_y=(1<<(limit+1))-1
        cache={}
        permitted=[]
        for values in requirement:
            mask=all_y
            for idx in np.flatnonzero(values>=0):
                n=int(values[idx]);key=(int(idx),n)
                if key not in cache:
                    low,high=map(int,full[idx,[1,3]])
                    cache[key]=vertical_mask(low,high,h,n,limit)&~vertical_mask(low,high,h,n+1,limit)
                mask&=cache[key]
                if not mask:
                    break
            permitted.append(mask)
        rx=np.maximum(0,np.minimum(xs[:,None]+w,reduced[:,2])-np.maximum(xs[:,None],reduced[:,0]))
        r_height=np.minimum(h,reduced[:,3]-reduced[:,1])
        minimum={}
        for t in queries:
            denominator=(t[0]+t[1])*np.maximum(rx,1)
            minimum[t]=(t[0]*(size+r_area)+denominator-1)//denominator
        decision_masks={}
        for num,x in enumerate(xs):
            allowed=permitted[int(inverse[num])]
            if not allowed:
                continue
            for t in queries:
                witness=examples[t]
                if len(witness)==2 or (False in witness and not possible[t].any()):
                    continue
                yh=0
                for j in np.flatnonzero((rx[num]>0)&(minimum[t][num]<=r_height)):
                    n=int(minimum[t][num,j]);key=(int(j),n)
                    if key not in decision_masks:
                        low,high=map(int,reduced[j,[1,3]])
                        decision_masks[key]=vertical_mask(low,high,h,n,limit)
                    yh|=decision_masks[key]
                for val,bits in ((True,allowed&yh),(False,allowed&~yh)):
                    if bits and val not in witness:
                        y=(bits&-bits).bit_length()-1
                        witness[val]=[int(x),y,int(x+w),y+h]
            if all(len(v)==2 for v in examples.values()):
                return examples
    if not all(examples.values()):
        raise ValueError('No rectangular target satisfies the supplied record.')
    return examples


def verify_small():
    w,h=4,3
    rect=np.array([(x,y,u,v) for x in range(w) for u in range(x+1,w+1)
                   for y in range(h) for v in range(y+1,h+1)])
    for ff,rr in [([0,8,13],[15,9]),([17,21],[4,18,40]),([21],[9])]:
        f,r=rect[ff],rect[rr]
        obs=common(f,rect)
        withsize=area(rect)
        cross=common(r,rect)
        values={t:reached(cross,area(r),withsize,*t) for t in THRESHOLDS}
        for j in range(len(rect)):
            eligible=(obs==obs[:,j,None]).all(axis=0)&(withsize==withsize[j])
            examples=resolve(f,r,int(withsize[j]),obs[:,j],THRESHOLDS,w,h)
            assert all(set(examples[t])==set(values[t][eligible].tolist()) for t in THRESHOLDS)


def evaluate(keys,groups,primary,fo,raw,targets,records):
    rows=[]
    for i,k in enumerate(keys):
        cal=padded(raw[i],int(fo[i]))
        f,r=cal[records[k,'all60'][1]],cal[records[k,'joint'][1]]
        gt=targets[i]
        if not len(gt):
            continue
        sizes=area(gt);a=common(f,gt)
        lo,hi=bounds(f,r,sizes,a)
        yes={t:reached(lo,area(r),sizes,*t) for t in THRESHOLDS}
        no={t:~reached(hi,area(r),sizes,*t) for t in THRESHOLDS}
        for j,size in enumerate(sizes):
            unresolved=[t for t in THRESHOLDS if not (yes[t][j] or no[t][j])]
            proof=resolve(f,r,int(size),a[:,j],unresolved,min_side=13) if unresolved else {}
            for t in THRESHOLDS:
                status='hit' if yes[t][j] else ('miss' if no[t][j] else 'unresolved')
                exact=status
                examples=proof.get(t,{})
                for v,box in examples.items():
                    shape=np.array([box])
                    assert ((shape[:,2:]-shape[:,:2])>=13).all()
                    assert area(shape)[0]==size and np.array_equal(common(f,shape)[:,0],a[:,j])
                    assert reached(common(r,shape),area(r),np.array([size]),*t)[0]==v
                if examples:
                    exact='ambiguous' if len(examples)==2 else ('hit' if True in examples else 'miss')
                # Direct target coordinates enter the accuracy check after the decision.
                truth=bool(reached(common(r,gt[j:j+1]),area(r),np.array([size]),*t)[0])
                assert exact=='ambiguous' or ((exact=='hit')==truth)
                rows.append(dict(group=groups[i],key=k,primary=int(primary[i]),component=j,
                   threshold=t[0]/t[1],area_status=status,rectangle_status=exact,actual=int(truth),
                   hit_witness=' '.join(map(str,examples.get(True,[]))),
                   miss_witness=' '.join(map(str,examples.get(False,[])))))
    return rows


def card():
    with np.load(ROOT/'inputs/candidate_banks.npz',allow_pickle=False) as d:
        keys,groups,folds,boxes,gt,ptr=(d[k] for k in ('keys','groups','folds','boxes','gt','offsets'))
    return keys,groups,np.ones(len(keys)),np.where(groups=='B1',folds,-1),boxes,[gt[a:b] for a,b in zip(ptr,ptr[1:])]


def run(dest,tables):
    verify_small()
    rows=evaluate(*card(),saved_lists(dest/'response_ids.npz'))
    g=dict(np.load(ROOT/'external/fan_geometry.npz',allow_pickle=False))
    b=dict(np.load(ROOT/'external/fan_candidates.npz',allow_pickle=False))
    rows+=evaluate(b['keys'],['FAN']*len(b['keys']),g['primary'],np.full(len(b['keys']),-1),b['boxes'],
                   [g['boxes'][a:z] for a,z in zip(g['offsets'],g['offsets'][1:])],saved_lists(dest/'fan_ids.npz'))
    csv_out(dest/'rectangle_bound_regions.csv',rows)
    counts=[]
    for group in (*PANELS,'CARD','Fan55','Fan67'):
        for t in (.5,.7):
            rr=[r for r in rows if r['threshold']==t and (r['group']==group or (group=='CARD' and r['group'] in PANELS)
                   or (group in ('Fan55','Fan67') and r['group']=='FAN' and (group=='Fan67' or r['primary'])))]
            counts.append(dict(group=group,threshold=t,regions=len(rr),
                         area_decided=sum(r['area_status']!='unresolved' for r in rr),
                         exact_hits=sum(r['rectangle_status']=='hit' for r in rr),
                         exact_misses=sum(r['rectangle_status']=='miss' for r in rr),
                         ambiguous=sum(r['rectangle_status']=='ambiguous' for r in rr)))
    csv_out(dest/'rectangle_bound_counts.csv',counts)
    reference={(r['group'],float(r['threshold'])):r for r in read(dest/'overlap_bound_counts.csv')}
    labels={**LABEL,'CARD':'CARD, descriptive total','Fan55':'Pothole, published','Fan67':'Pothole, all'}
    display=[]
    for r in counts:
        if r['threshold']==.5:
            a=reference[r['group'],.5]
            display.append([labels[r['group']],r['regions'],a['coordinate_hit'],
                     f"{a['metric_hit']}/{a['metric_miss']}",f"{a['proved_hit']}/{a['proved_miss']}",
                     f"{r['exact_hits']}/{r['exact_misses']}",r['ambiguous'],a['reduced_hits']])
    tex_out(tables/'decision_rectangle_bounds.tex',display)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    a=p.parse_args()
    run(a.out,a.tables)
