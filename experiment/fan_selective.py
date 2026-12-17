"""Run fast Selective Search on public RGBs and preserve its first 900 proposals."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from fan_geometry import HEIGHT, WIDTH, ROOT, SERIES, image


def build(source, dest):
    if cv2.__version__ != '4.12.0' or not hasattr(cv2, 'ximgproc'):
        raise ValueError('This raw comparator uses opencv-contrib-python-headless 4.12.0.88.')
    cv2.setNumThreads(1)
    blobs = json.loads((ROOT/'external/fan_rgb_blobs.json').read_text('utf8'))['hashes']
    keys, boxes, offsets, pools, pool_offsets, totals = [], [], [0], [], [0], []
    for s, frames in enumerate(SERIES, 1):
        for n in range(1, frames+1):
            key = f'dataset{s}_{n:02d}'
            bgr = image(source, f'dataset{s}/rgb/{n:02d}', blobs)
            native_h,native_w = bgr.shape[:2]
            width = 512
            height = round(native_h*width/native_w)
            bgr = cv2.resize(bgr,(width,height),interpolation=cv2.INTER_AREA)
            cv2.setRNGSeed(53053)
            method = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
            method.setBaseImage(bgr)
            method.switchToSelectiveSearchFast()
            proposals = np.asarray(method.process(), dtype=np.int32).reshape(-1,4)
            xy, wh = proposals[:900,:2], proposals[:900,2:4]
            scale = np.array([WIDTH/width, HEIGHT/height])
            rect = np.column_stack((np.floor(xy*scale),np.ceil((xy+wh)*scale))).astype(np.int32)
            keys.append(key)
            pools.append(rect)
            pool_offsets.append(pool_offsets[-1]+len(rect))
            boxes.append(rect[:20])
            offsets.append(offsets[-1]+len(rect[:20]))
            totals.append(len(proposals))
            print(f'{key}: {len(proposals)} proposals', flush=True)
    np.savez_compressed(dest,keys=keys,boxes=np.vstack(boxes),offsets=offsets,all_counts=totals,
                        pool=np.vstack(pools),pool_offsets=pool_offsets)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'external/fan_selective.npz')
    args=p.parse_args()
    build(args.source,args.out)
