"""Choose the standard control on B1, freeze it, then evaluate the remaining panels."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import time

# Small per-pair matrix products run efficiently on one BLAS thread.
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
from selection import (STANDARD, PROPOSED, Donors, describe, infer, overlap, padded,
                       standard_lists)

ROOT = Path(__file__).resolve().parent
ALL = STANDARD + PROPOSED
USUAL = (5,10,20)


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(phase, dest):
    dest.mkdir(parents=True, exist_ok=True)
    file=ROOT/'inputs/candidate_banks.npz'
    with np.load(file,allow_pickle=False) as data:
        boxes, scores, groups = data['boxes'],data['scores'],data['groups']
        seq, keys, folds = data['seq'],data['keys'],data['folds']
        target, offsets = data['gt'],data['offsets']
    labels=[target[offsets[i]:offsets[i+1]] for i in range(len(groups))]
    assert len(groups)==len(set(keys))==709 and len(target)==849
    file_id=hashlib.sha256(file.read_bytes()).hexdigest()
    rule_id=hashlib.sha256((ROOT/'selection.py').read_bytes()).hexdigest()
    spec_id=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()
    stamp={'bank':file_id,'specification':spec_id,'rule':rule_id}
    lock_path=dest/'control.json'
    if phase=='transfer':
        lock=json.loads(lock_path.read_text(encoding='utf8'))
        assert all(lock[k]==v for k,v in stamp.items()), 'Bank, specification or rule changed'
    else:
        lock={}
    features, orders=zip(*(describe(boxes[i],scores[i]) for i in range(len(groups))))
    features,orders=np.array(features),np.array(orders)
    pred, region_rows, audit=[], [], []
    frame_keys=[]
    for f in (range(5) if phase=='b1' else [-1]):
        train=np.flatnonzero((groups=='B1') & ((folds!=f) if f>=0 else True))
        test=np.flatnonzero(((groups=='B1')&(folds==f)) if f>=0 else groups!='B1')
        assert not set(keys[train]) & set(keys[test]) and not set(seq[train]) & set(seq[test])
        model=Donors.fit(boxes,labels,features,orders,train,f)
        for i in test:
            raw=boxes[i]
            expanded=padded(raw,f)
            standard=standard_lists(raw,scores[i])
            start=time.perf_counter()
            other, n_proxy=infer(raw,scores[i],expanded,features[i],orders[i],model)
            duration=time.perf_counter()-start
            selected={**standard,**other}
            assert all(len(set(ids))==20 and min(ids)>=0 and max(ids)<900 for ids in selected.values())
            idx=np.stack([selected[m] for m in ALL])
            frame_keys.append(keys[i])
            pred.append(idx)
            audit.append(dict(group=groups[i],seq=seq[i],key=keys[i],n_proxy=n_proxy,
                              compute_all_new_controls_seconds=duration))
            # The annotation array is used for evaluation only after all methods have returned IDs.
            gt=labels[i]
            iou=overlap(expanded,gt)
            maxima=np.maximum.accumulate(iou[idx],axis=1)[:,np.array(USUAL)-1]
            for j in range(len(gt)):
                rec=dict(group=groups[i],seq=seq[i],key=keys[i],gt=j,height=int(gt[j,3]-gt[j,1]),
                         available=iou[:,j].max())
                for k,cap in enumerate(USUAL):
                    for h,m in enumerate(ALL):
                        rec[f'{m}_{cap}']=float(maxima[h,k,j])
                region_rows.append(rec)
        print(phase,'fold',f,'pairs',len(test),flush=True)
    write_csv(dest/(phase+'_regions.csv'),region_rows)
    write_csv(dest/(phase+'_pairs.csv'),audit)
    np.savez_compressed(dest/(phase+'_ids.npz'),keys=frame_keys,names=ALL,ids=np.asarray(pred,dtype=np.int16))
    if phase=='b1':
        counts={m:[sum(r[m+'_20']>=t for r in region_rows) for t in (.5,.7)] for m in STANDARD}
        selected=max(STANDARD,key=lambda name:tuple(counts[name]))
        lock={**stamp,'baseline':selected,'B1_counts_50_70':counts,'ties_use':STANDARD}
        lock_path.write_text(json.dumps(lock,indent=2)+'\n',encoding='utf8')
        print('B1 selection',selected,counts[selected])
    print('Finished',phase,len(region_rows),'regions.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['b1','transfer','both'],default='both',nargs='?')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    opt=p.parse_args()
    for stage in (['b1','transfer'] if opt.phase=='both' else [opt.phase]):
        run(stage,opt.out)
