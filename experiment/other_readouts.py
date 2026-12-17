"""Use full-budget overlap records to evaluate output lists from separate RGB and depth methods."""
import argparse
from pathlib import Path
import numpy as np
from anchor_prefixes import count_rectangles
from analyse import csv_out,tex_out
from overlap_bounds import area,bounds,common,reached
from prefix_schedule import saved_lists
from rectangle_bounds import ROOT
from selection import padded

def classify_record(f,r,s,measured):
    s=int(s)
    lo,hi=bounds(f,r,np.array([s]),measured[:,None])
    if reached(lo,area(r),np.array([s]),1,2)[0]: return 'hit'
    if not reached(hi,area(r),np.array([s]),1,2)[0]: return 'miss'
    return count_rectangles(f,r,s,measured)[1]

def run(dest,tables):
    geom=dict(np.load(ROOT/'external/fan_geometry.npz'))
    bank=dict(np.load(ROOT/'external/fan_candidates.npz'))
    lists=saved_lists(dest/'fan_ids.npz')
    controls={n:dict(np.load(ROOT/f'external/fan_{n}.npz')) for n in ('selective','disparity')}
    rows=[]
    for i,k in enumerate(bank['keys']):
        if not geom['primary'][i]: continue
        f=padded(bank['boxes'][i],-1)[lists[k,'all60'][1]]
        gt=geom['boxes'][geom['offsets'][i]:geom['offsets'][i+1]]
        sizes=area(gt);measured=common(f,gt)
        for method,b in controls.items():
            assert b['keys'][i]==k
            r=b['boxes'][b['offsets'][i]:b['offsets'][i+1]].astype(int)
            assert 0<len(r)<=20
            assert not any(np.any((f==box).all(axis=1)) for box in r)
            for n in (2,20):
                predicted=[classify_record(f[:n],r,s,measured[:n,j]) for j,s in enumerate(sizes)]
                truth=reached(common(r,gt),area(r),sizes,1,2)
                for j,v in enumerate(predicted):
                    assert v=='ambiguous' or ((v=='hit')==truth[j])
                    rows.append(dict(key=k,component=j,method=method,anchors=n,status=v,actual=int(truth[j]),
                        outputs=len(r),shared=sum(bool(np.any((f[:n]==x).all(axis=1))) for x in r)))
    csv_out(dest/'other_readout_bounds.csv',rows)
    display=[]
    for m,label in [('selective','Selective Search'),('disparity','Disparity components')]:
        for n in (2,20):
            rr=[v for v in rows if v['method']==m and v['anchors']==n]
            h=sum(v['status']=='hit' for v in rr);z=sum(v['status']=='miss' for v in rr)
            display.append([label,n,len(rr),h,z,len(rr)-h-z,f'{h}--{len(rr)-z}',sum(v['actual'] for v in rr)])
            print(display[-1],'regions without a returned box',sum(v['outputs']==0 for v in rr),
                  'shared geometry in distinct frames',len({v['key'] for v in rr if v['shared']}))
    tex_out(tables/'decision_other_readouts.tex',display)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    a=p.parse_args()
    run(a.out,a.tables)
