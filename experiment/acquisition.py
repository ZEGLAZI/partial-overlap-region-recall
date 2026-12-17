"""Replay pre-segmentation window policies at matched prompt and final-list budgets."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
from selection import overlap, padded, nms_fill


ROOT=Path(__file__).resolve().parent
CONTROLS=['geometric','spatial','singleton','singleton_nms','intersection']
POLICIES=[*CONTROLS,'opportunity']
BUDGETS=(15,30,45,60)


def facility(matrix):
    """Select the largest marginal increment in sum of columnwise maxima."""
    current=np.zeros(matrix.shape[1])
    unused=np.ones(len(matrix),dtype=bool)
    ids=[]
    for _ in range(len(matrix)):
        gain=np.maximum(matrix-current,0).sum(axis=1)
        gain[~unused]=-np.inf
        high=gain.max()
        if high<=1e-12:
            ids.extend(np.flatnonzero(unused))
            break
        j=np.flatnonzero(gain>=high-1e-13)[0]
        ids.append(j)
        current=np.maximum(current,matrix[j])
        unused[j]=False
    assert len(set(ids))==len(matrix)
    return np.asarray(ids)


class Support:
    def __init__(self, targets):
        nonempty=[np.unique(b,axis=0) for b in targets if len(b)]
        sizes=np.array([len(x) for x in nonempty])
        self.start=np.cumsum(sizes)-sizes
        self.boxes,self.flat=np.unique(np.vstack(nonempty),axis=0,return_inverse=True)
        self.cache={}

    def similarity(self, windows):
        values=[]
        for w in windows:
            key=tuple(w.tolist())
            if key not in self.cache:
                similarity=overlap(w,self.boxes)[0]
                self.cache[key]=np.maximum.reduceat(similarity[self.flat],self.start)
            values.append(self.cache[key])
        return np.asarray(values)


def learn(train,windows,boxes,targets,fold):
    supported=[]; intersecting=[]
    for i in train:
        gt=targets[i]
        hits=overlap(padded(boxes[i],fold),gt).reshape(60,15,len(gt)).max(axis=1)>=.50
        close=overlap(windows[i],gt)>0
        for g in range(len(gt)):
            supported.append(windows[i][hits[:,g]])
            intersecting.append(windows[i][close[:,g]])
    return Support(supported),Support(intersecting)


def presegmentation(windows, models):
    successful,intersects=models
    empirical=successful.similarity(windows)
    credit=empirical.sum(axis=1)
    singleton=np.argsort(-credit,kind='stable')
    result={'geometric':np.arange(60),'spatial':facility(overlap(windows,windows)),
            'singleton':singleton,'singleton_nms':nms_fill(windows,singleton,[],.30,60),
            'intersection':facility(intersects.similarity(windows)),
            'opportunity':facility(empirical)}
    assert all(len(set(order))==60 for order in result.values())
    return result


def emit(raw_subset, scores_subset):
    return nms_fill(raw_subset,np.argsort(-scores_subset,kind='stable'),[],.45,20)


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def run(phase,dest):
    with np.load(ROOT/'inputs/candidate_banks.npz',allow_pickle=False) as data, np.load(ROOT/'inputs/coarse_windows.npz',allow_pickle=False) as geom:
        keys,windows=geom['keys'],geom['windows']
        assert np.array_equal(keys,data['keys'][:613])
        groups,seq,folds=data['groups'][:613],data['seq'][:613],data['folds'][:613]
        raw,scores=data['boxes'][:613],data['scores'][:613]
        gt,ptr=data['gt'],data['offsets']
    labels=[gt[ptr[i]:ptr[i+1]] for i in range(len(groups))]
    dest.mkdir(parents=True,exist_ok=True)
    spec=hashlib.sha256((ROOT/'acquisition_protocol.json').read_bytes()).hexdigest()
    rule=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lock=dest/'acquisition_control.json'
    if phase=='transfer':
        stored=json.loads(lock.read_text(encoding='utf8'));assert stored['specification']==spec and stored['rule']==rule
    rr=[];list_ids=[];window_ids=[];pair_keys=[]
    for f in (range(5) if phase=='b1' else [-1]):
        train=np.flatnonzero((groups=='B1')&((folds!=f) if f>=0 else True))
        test=np.flatnonzero(((groups=='B1')&(folds==f)) if f>=0 else groups!='B1')
        assert not set(seq[test])&set(seq[train])
        models=learn(train,windows,raw,labels,f)
        for i in test:
            # This call receives only pre-SAM query geometry and B1 training summaries.
            policies=presegmentation(windows[i],models)
            pair_keys.append(keys[i]);window_ids.append([policies[m] for m in POLICIES])
            chosen=np.empty((len(POLICIES),len(BUDGETS),20),dtype=int)
            for m,name in enumerate(POLICIES):
                order=policies[name]
                for b,budget in enumerate(BUDGETS):
                    ids=(15*np.sort(order[:budget])[:,None]+np.arange(15)).ravel()
                    assert len(ids)==15*budget and len(set(ids))==len(ids)
                    # Only generated candidates enter the common output selector.
                    chosen[m,b]=ids[emit(raw[i,ids],scores[i,ids])]
            assert np.all(chosen[:,-1]==chosen[0,-1])
            list_ids.append(chosen)
            # Ground truth is read only after acquiring and ranking.
            iou=overlap(padded(raw[i],f),labels[i])
            available=iou.reshape(60,15,-1).max(axis=1)
            final=iou[chosen].max(axis=2)
            for j in range(len(labels[i])):
                row=dict(group=groups[i],seq=seq[i],key=keys[i],gt=j)
                for m,name in enumerate(POLICIES):
                    for b,budget in enumerate(BUDGETS):
                        row[f'{name}_{budget}']=final[m,b,j]
                        row[f'bank_{name}_{budget}']=available[policies[name][:budget],j].max()
                rr.append(row)
        print(phase,'fold',f,'pairs',len(test),flush=True)
    write_csv(dest/('acquisition_'+phase+'.csv'),rr)
    np.savez_compressed(dest/('acquisition_'+phase+'_ids.npz'),keys=pair_keys,policies=POLICIES,budgets=BUDGETS,
                        windows=np.array(window_ids,dtype=np.int8),ids=np.array(list_ids,dtype=np.int16))
    if phase=='b1':
        counts={m:[int(sum(r[m+'_30']>=t for r in rr)) for t in (.5,.7)] for m in CONTROLS}
        baseline=max(CONTROLS,key=lambda m:tuple(counts[m]))
        lock.write_text(json.dumps(dict(baseline=baseline,B1_counts=counts,specification=spec,rule=rule),indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['b1','transfer','both'],nargs='?',default='both')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    opt=p.parse_args()
    for part in (['b1','transfer'] if opt.phase=='both' else [opt.phase]):
        run(part,opt.out)
