"""Recover coarse windows from the reproducible point grid using no mask outputs."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import zipfile

import numpy as np


ROOT=Path(__file__).resolve().parent


def recover(points,frame):
    prefix=frame['dataset']+'|'+frame['seq']+'|'+str(frame['ts'])+'|'
    sizes=np.array([[72,48],[112,64],[160,80]])
    u=np.empty((60,2,2))
    for w in range(60):
        for j,seed in enumerate((5002,5003)):
            h=hashlib.sha1((str(seed)+'|'+prefix+str(w)).encode()).hexdigest()[:12]
            u[w,j]=np.random.default_rng(int(h,16)).random(2)
    origin=points[:,None,:,:]-2-(sizes[None,:,None,:]-4)*u[:,None,:,:]
    nearest=np.rint(origin.mean(axis=2))
    fit=(np.abs(origin-nearest[:,:,None,:]).max(axis=(2,3))<1e-6)
    assert (fit.sum(axis=1)==1).all()
    scale=fit.argmax(axis=1)
    lo=nearest[np.arange(60),scale].astype(int)
    wh=sizes[scale]
    assert (((lo-[0,int(.54*1282)])%(wh//2))==0).all()
    return np.column_stack((lo,lo+wh))


def main(path):
    with (ROOT.parent/'data/pairs.csv').open(encoding='utf-8-sig',newline='') as stream:
        frames=list(csv.DictReader(stream))[:613]
    keys=[f['key'] for f in frames]
    windows=[]
    with zipfile.ZipFile(path) as archive:
        manifest=json.loads(archive.read('lock.json'))['frames']
        for k in keys:
            with np.load(io.BytesIO(archive.read('records/e8_'+k+'.npz')),allow_pickle=False) as rec:
                windows.append(recover(rec['points'][0],manifest[k]))
    np.savez_compressed(ROOT/'inputs/coarse_windows.npz',keys=keys,windows=np.array(windows,dtype=np.int16))
    print('Reconstructed 36780 coarse windows from pre-segmentation point locations.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    main(p.parse_args().archive)
