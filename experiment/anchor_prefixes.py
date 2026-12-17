"""Count integer rectangles and test recall with successive prefixes of the full output."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import time
import numpy as np
from analyse import csv_out,read,tex_out
from joint_cells import frames
from rectangle_bounds import ROOT,vertical_mask
from overlap_bounds import area,bounds,common,reached

from rectangle_geometry import feasible_bands,hit_mask


def decide_band(boxes,cut,x1,x2,ys,w,h,height,hit,miss):
    left,right=boxes[:,0],boxes[:,2]
    def overlap_x(x):
        return np.maximum(0,np.minimum(x+w,right)-np.maximum(x,left))
    # Best overlap in the band occurs at a clamped, left-aligned placement.
    best=overlap_x(np.clip(left,x1,x2))
    any_hit=hit_mask(boxes,cut,best,h,height-h)
    hit=hit or bool(ys&any_hit)
    if miss or bool(ys&~any_hit): return hit,True
    # Worst horizontal overlap is attained at one of the interval endpoints.
    worst=np.minimum(overlap_x(x1),overlap_x(x2))
    if ys&~hit_mask(boxes,cut,worst,h,height-h):
        for x in range(x1,x2+1):
            if ys&~hit_mask(boxes,cut,overlap_x(x),h,height-h): return hit,True
    return hit,False

def count_rectangles(full,reduced,size,measured,known='',width=1280,height=1282,side=13):
    total=0;hit=known=='hit';miss=known=='miss'
    cut=(size+area(reduced)+2)//3    # IoU >= 1/2
    for w in range(side,min(width,size//side)+1):
        if size%w: continue
        h=size//w
        if h<side or h>height: continue
        for x1,x2,ys in feasible_bands(full,measured,w,h,width,height):
            total+=(x2-x1+1)*ys.bit_count()
            if not known and not (hit and miss):
                hit,miss=decide_band(reduced,cut,x1,x2,ys,w,h,height,hit,miss)
    if not total or not (hit or miss):
        raise ValueError('No feasible rectangle or decision')
    return total,('ambiguous' if hit and miss else ('hit' if hit else 'miss'))

def verify_small():
    width,height=6,5
    rectangles=np.array([(x,y,u,v) for x in range(width) for u in range(x+1,width+1)
                         for y in range(height) for v in range(y+1,height+1)])
    ar=area(rectangles);rng=np.random.default_rng(411)
    for n in (1,2,5):
        for _ in range(3):
            f=rectangles[rng.choice(len(rectangles),n,False)]
            r=rectangles[rng.choice(len(rectangles),7,False)]
            obs=common(f,rectangles)
            cross=reached(common(r,rectangles),area(r),ar,1,2)
            for i in range(0,len(rectangles),3):
                keep=(ar==ar[i])&(obs==obs[:,i,None]).all(axis=0)
                tot,stat=count_rectangles(f,r,int(ar[i]),obs[:,i],width=width,height=height,side=1)
                vals=cross[keep]
                assert tot==keep.sum() and stat==('hit' if vals.all() else ('ambiguous' if vals.any() else 'miss'))

def run(dest,tables,timing=None):
    verify_small()
    rows=[];times=[]
    old={(r['key'],int(r['component'])):r['rectangle_status'] for r in read(dest/'rectangle_bound_regions.csv')
         if float(r['threshold'])==.5}
    zero={(r['key'],int(r['component'])):r['status'] for r in read(dest/'area_only_control.csv')
          if float(r['threshold'])==.5}
    for group,k,pr,f,r,gt in frames(dest):
        sizes=area(gt);measure=common(f,gt)
        limits={}
        for n in (1,2,5,10,20):
            lo,hi=bounds(f[:n],r,sizes,measure[:n])
            limits[n]=(reached(lo,area(r),sizes,1,2),~reached(hi,area(r),sizes,1,2))
        for i,s in enumerate(map(int,sizes)):
            prior=sum((1281-w)*(1283-s//w) for w in range(13,min(1280,s//13)+1)
                      if s%w==0 and 13<=s//w<=1282)
            stat=zero[k,i]
            for n in (0,1,2,5,10,20):
                count=prior;decision=stat
                if n:
                    yes,no=limits[n]
                    known='hit' if yes[i] else ('miss' if no[i] else '')
                    start=time.perf_counter()
                    count,decision=count_rectangles(f[:n],r,s,measure[:n,i],known)
                    if timing: times.append([group,k,i,n,time.perf_counter()-start])
                assert 1<=count<=prior and (stat=='ambiguous' or stat==decision)
                prior=count;stat=decision
                rows.append(dict(group=group,key=k,primary=pr,component=i,anchors=n,compatible=count,status=decision))
            assert stat==old[k,i]
    csv_out(dest/'anchor_prefix_regions.csv',rows)
    display=[]
    for group,label in [('CARD','CARD'),('Fan55','Pothole, published')]:
        for n in (0,1,2,5,10,20):
            rr=[v for v in rows if v['anchors']==n and ((group=='CARD' and v['group']!='FAN')
                or (group=='Fan55' and v['group']=='FAN' and v['primary']))]
            counts=Counter(r['status'] for r in rr); c=np.array([r['compatible'] for r in rr])
            mult=sum(r['status']!='ambiguous' and r['compatible']>1 for r in rr)
            display.append([label,n,counts['hit'],counts['miss'],counts['ambiguous'],int((c==1).sum()),
                            mult,format(float(np.median(c)),',.1f').removesuffix('.0')])
            print(group,n,display[-1][2:])
    tex_out(tables/'decision_anchor_prefixes.tex',display)
    if timing:
        timing.write_text(json.dumps(dict(system=platform.platform(),processor=platform.processor(),
                   python=platform.python_version(),numpy=np.__version__,units='seconds',rows=times),
                   separators=(',',':'))+'\n','utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    p.add_argument('--timing',type=Path)
    a=p.parse_args()
    run(a.out,a.tables,a.timing)
