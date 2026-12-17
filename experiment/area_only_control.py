"""Retain the target area and integer rectangle geometry, withholding all anchor counts."""
import argparse
from pathlib import Path
import numpy as np
from rectangle_bounds import card, resolve, ROOT, THRESHOLDS
from overlap_bounds import area, common, reached
from prefix_schedule import saved_lists
from selection import padded
from analyse import csv_out

def classify(boxes, size, width, height, side, t):
    p,q=t
    dims=np.array([(w,size//w) for w in range(side,min(width,size//side)+1)
                   if size%w==0 and side<=size//w<=height],dtype=int)
    if not len(dims):
        raise ValueError('No feasible target shape')
    spans=boxes[:,2:]-boxes[:,:2]
    # An aligned placement attains both one-dimensional maxima for any in-domain box.
    maximum=np.minimum(dims[:,None,:],spans).prod(axis=2)
    if not ((p+q)*maximum>=p*(area(boxes)+size)).any():
        return 'miss'
    w,h=dims[0]
    corners=np.array([[x,y,x+w,y+h] for x in (0,width-w) for y in (0,height-h)])
    if not reached(common(boxes,corners),area(boxes),area(corners),p,q).all():
        return 'ambiguous'
    whole=np.array([[0,0,width,height]])
    outcomes=resolve(whole,boxes,size,np.array([size]),[t],width,height,side)[t]
    return 'ambiguous' if len(outcomes)==2 else 'hit'

def verify_small():
    width,height=6,5
    rectangles=np.array([(x,y,u,v) for x in range(width) for u in range(x+1,width+1)
                         for y in range(height) for v in range(y+1,height+1)])
    rng=np.random.default_rng(42)
    for count in (1,4,12):
        for _ in range(4):
            boxes=rectangles[rng.choice(len(rectangles),count,replace=False)]
            for size in np.unique(area(rectangles)):
                targets=rectangles[area(rectangles)==size]
                for t in THRESHOLDS:
                    truth=reached(common(boxes,targets),area(boxes),area(targets),*t)
                    expected='hit' if truth.all() else ('ambiguous' if truth.any() else 'miss')
                    assert classify(boxes,int(size),width,height,1,t)==expected

def run(dest):
    verify_small()
    keys,_,_,folds,boxes,targets=card()
    geom=dict(np.load(ROOT/'external/fan_geometry.npz'))
    bank=dict(np.load(ROOT/'external/fan_candidates.npz'))
    fan_gt=[geom['boxes'][a:b] for a,b in zip(geom['offsets'],geom['offsets'][1:])]
    rows=[]
    for group,ks,fs,bs,gt,primary,name in [
        ('CARD',keys,folds,boxes,targets,np.ones(len(keys)), 'response_ids'),
        ('FAN',bank['keys'],[-1]*len(fan_gt),bank['boxes'],fan_gt,geom['primary'],'fan_ids')]:
        lists=saved_lists(dest/(name+'.npz'))
        for i,k in enumerate(ks):
            reduced=padded(bs[i],int(fs[i]))[lists[k,'joint'][1]]
            assert (reduced[:,:2]>=0).all() and (reduced[:,2:]<=[1280,1282]).all()
            for j,s in enumerate(area(gt[i])):
                for t in THRESHOLDS:
                    status=classify(reduced,int(s),1280,1282,13,t)
                    actual=reached(common(reduced,gt[i][j:j+1]),area(reduced),np.array([s]),*t)[0]
                    assert status=='ambiguous' or ((status=='hit')==actual)
                    rows.append(dict(group=group,key=k,component=j,primary=int(primary[i]),threshold=t[0]/t[1],status=status))
    csv_out(dest/'area_only_control.csv',rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    run(parser.parse_args().out)
