"""Construct a disparity-only Otsu/component baseline on all public frames."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from fan_geometry import HEIGHT, WIDTH, ROOT, SERIES, image


def detect(disp):
    """Threshold the lower mode of positive road disparities and rank by deficit mass."""
    h,w=disp.shape
    valid=disp>0
    road=valid.copy()
    road[:int(.54*h)]=False
    if not np.any(road):
        return np.empty((0,4),dtype=np.int32),0
    cutoff,_=cv2.threshold(disp[road].reshape(-1,1),0,1,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    dark=(road&(disp<=cutoff)).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(dark,connectivity=8)
    if n==1:
        return np.empty((0,4),dtype=np.int32),cutoff
    ref=float(np.median(disp[road]))
    mass=np.bincount(labels[dark!=0],weights=np.maximum(ref-disp[dark!=0].astype(float),0),minlength=n)
    ids=np.argsort(-mass[1:],kind='stable')[:20]+1
    xy=stats[ids,:2]
    wh=stats[ids,2:4]
    scale=np.array([WIDTH/w,HEIGHT/h])
    return np.column_stack((np.floor(xy*scale),np.ceil((xy+wh)*scale))).astype(np.int32),cutoff


def build(source,out):
    blobs=json.loads((ROOT/'external/fan_blobs.json').read_text('utf8'))['hashes']
    keys,boxes,ptr,thresholds=[],[],[0],[]
    for s,frames in enumerate(SERIES,1):
        for i in range(1,frames+1):
            disp=image(source,f'dataset{s}/disp_tg/{i:02d}',blobs)
            pred,t=detect(disp)
            keys.append(f'dataset{s}_{i:02d}')
            boxes.append(pred)
            ptr.append(ptr[-1]+len(pred))
            thresholds.append(t)
    np.savez_compressed(out,keys=keys,boxes=np.concatenate(boxes),offsets=ptr,thresholds=thresholds)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'external/fan_disparity.npz')
    args=p.parse_args()
    build(args.source,args.out)
