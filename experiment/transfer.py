"""Fixed geometry controls and budget allocation before segmentation."""
from pathlib import Path
import argparse
import hashlib
import heapq
import json

import numpy as np

from acquisition import Support, emit, facility
from analyse import csv_out, read
from selection import overlap, padded, nms_fill

ROOT = Path(__file__).resolve().parent
CUTS = (15, 30, 45, 60)
CONTROLS = ('stereo','mask_single','single',*(f'nms{x}' for x in CUTS),
            'direct_single','direct_greedy','rank_single','rank_greedy')
TRAINED = ('joint','allocated')
NAMES = dict(stereo='Stereo order',mask_single='Individual mask-support scores',
             single='Individual intersection scores',direct_single='Direct annotation IoU, individual',
             direct_greedy='Direct annotation IoU, joint',rank_single='Fixed ranks, individual',
             rank_greedy='Fixed ranks, joint',joint='Intersection coverage, 30 per pair',
             allocated='Intersection coverage, variable budget',all60='All 60 windows')
NAMES.update({f'nms{x}':f'Intersection scores and NMS {x/100:.2f}' for x in CUTS})
WITHOUT_GEOMETRY = ('stereo','rank_single','rank_greedy','all60')


def fit_records(indices, windows, boxes, annotations, fold):
    """Compile source-region evidence from the chosen B1 training pairs only."""
    opportunities, intersections, rectangles, gts = [], [], [], []
    for i in indices:
        gt = annotations[i]
        hits = overlap(padded(boxes[i], fold),gt).reshape(60,15,len(gt)).max(axis=1) >= .5
        close = overlap(windows[i],gt) > 0
        for g in range(len(gt)):
            rectangles.append(windows[i])
            opportunities.append(hits[:,g])
            intersections.append(close[:,g])
            gts.append(gt[g])
    return dict(train_rect=np.array(rectangles,dtype=np.int16),train_hit=np.array(opportunities,dtype=bool),
                train_close=np.array(intersections,dtype=bool),train_gt=np.array(gts,dtype=np.int16))


class Source:
    def __init__(self, fit):
        boxes, hits, close = (fit[k] for k in ('train_rect','train_hit','train_close'))
        self.gt = fit['train_gt']
        self.success = Support([b[h] for b,h in zip(boxes,hits)])
        self.intersection = Support([b[c] for b,c in zip(boxes,close)])
        rank_matrix = hits.T.astype(float)
        self.ranks = dict(stereo=np.arange(60),rank_single=np.argsort(-rank_matrix.sum(axis=1),kind='stable'),
                          rank_greedy=facility(rank_matrix),all60=np.arange(60))

    def orders(self, w):
        """Training summaries and the current frame's raw stereo rectangles suffice."""
        mat = self.intersection.similarity(w)
        single = np.argsort(-mat.sum(axis=1),kind='stable')
        direct = overlap(w,self.gt)
        joint = facility(mat)
        full_mass = mat.max(axis=0).sum()
        prefix = np.maximum.accumulate(mat[joint],axis=0).sum(axis=1)
        if full_mass > 0:
            prefix = prefix/full_mass
        gains = np.diff(prefix,prepend=0.)
        assert np.all(gains >= -1e-12) and np.all(np.diff(gains) <= 1e-11)
        policies = dict(self.ranks, mask_single=np.argsort(-self.success.similarity(w).sum(axis=1),kind='stable'),
                        single=single,direct_single=np.argsort(-direct.sum(axis=1),kind='stable'),
                        direct_greedy=facility(direct),joint=joint)
        for t in CUTS:
            policies[f'nms{t}'] = nms_fill(w,single,[],t/100,60)
        return policies,prefix


def allocate(indices, prefixes, timestamps, keys):
    """Optimize the separable prefix objective at exactly the uniform query cost."""
    lower, upper = 15,45
    count = {i:lower for i in indices}
    gain = {i:np.diff(prefixes[i],prepend=0.) for i in indices}
    queue = [(-gain[i][lower],timestamps[i],str(keys[i]),i) for i in indices]
    heapq.heapify(queue)
    for _ in range((30-lower)*len(indices)):
        _,_,_,i = heapq.heappop(queue)
        count[i] += 1
        if count[i] < upper:
            heapq.heappush(queue,(-gain[i][count[i]],timestamps[i],str(keys[i]),i))
    bought = [gain[i][count[i]-1] for i in indices if count[i]>lower]
    unbought = [gain[i][count[i]] for i in indices if count[i]<upper]
    assert sum(count.values()) == 30*len(indices)
    assert not bought or not unbought or min(bought)+1e-10 >= max(unbought)
    assert sum(prefixes[i][count[i]-1]-prefixes[i][29] for i in indices) >= -1e-9
    return count


def select(boxes,scores,window_ids):
    ids=(15*np.sort(window_ids)[:,None]+np.arange(15)).ravel()
    if len(set(ids))!=len(ids) or len(ids)<20:
        raise ValueError('Invalid generated set')
    return ids[emit(boxes[ids],scores[ids])]


def replay(indices,models,windows,groups,sequences,keys,timestamps,boxes,scores,annotations,fold):
    geometric={}; prefixes={}; budget={}; known=[i for i in indices if i in windows]
    for i in known:
        geometric[i],prefixes[i]=models.orders(windows[i])
    for seq in sorted({sequences[i] for i in known}):
        rows=[i for i in known if sequences[i]==seq]
        budget.update(allocate(rows,prefixes,timestamps,keys))
    regions=[]; images=[]; records=[]
    for i in indices:
        orders=geometric[i] if i in geometric else models.ranks
        plans={m:order[:(60 if m=='all60' else 30)] for m,order in orders.items()}
        if i in budget:
            plans['allocated']=orders['joint'][:budget[i]]
        choices={m:select(boxes[i],scores[i],ids) for m,ids in plans.items()}
        # Reference boxes are first read after the competing policies produce output IDs.
        iou=overlap(padded(boxes[i],fold),annotations[i])
        available=iou.reshape(60,15,-1).max(axis=1)
        base=dict(group=str(groups[i]),seq=str(sequences[i]),key=str(keys[i]),ts=int(timestamps[i]))
        for name,ids in plans.items():
            n=len(ids)
            chosen=choices[name]
            final=iou[chosen].max(axis=0)
            ceiling=available[ids].max(axis=0)
            images.append(dict(**base,method=name,windows=n,n_gt=len(final),
                               objective=prefixes[i][n-1] if name in TRAINED else ''))
            records.append((str(keys[i]),name,ids,chosen))
            for j,(f,c) in enumerate(zip(final,ceiling)):
                regions.append(dict(**base,gt=j,method=name,value=f,ceiling=c))
    return regions,images,records


def write_ids(path,records):
    full=np.full((len(records),60),-1,dtype=np.int8)
    for i,(_,_,ids,_) in enumerate(records):
        full[i,:len(ids)]=ids
    np.savez_compressed(path,keys=[r[0] for r in records],methods=[r[1] for r in records],
                        windows=full,ids=np.asarray([r[3] for r in records],dtype=np.int16))


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT/'inputs/candidate_banks.npz',allow_pickle=False) as b:
        boxes,scores,keys,seq,groups,folds,gt,offsets=(b[n] for n in ('boxes','scores','keys','seq','groups','folds','gt','offsets'))
    annotations=[gt[a:b] for a,b in zip(offsets[:-1],offsets[1:])]
    with np.load(ROOT/'inputs/coarse_windows.npz',allow_pickle=False) as d:
        assert np.array_equal(d['keys'],keys[:613])
        windows=dict(enumerate(d['windows']))
    pairs=read(ROOT.parent/'data/pairs.csv')
    assert [p['key'] for p in pairs]==keys.tolist()
    times=[int(p['timestamp']) for p in pairs]
    rows=[];images=[];record=[]
    fit=groups=='B1'
    for f in (0,1,2,3,4,-1):
        train=np.flatnonzero(fit & (folds!=f)) if f>=0 else np.flatnonzero(fit)
        test=np.flatnonzero(fit & (folds==f)) if f>=0 else np.flatnonzero(~fit)
        assert not set(seq[test]).intersection(seq[train])
        if f==-1:
            counts={m:[int(sum(r['method']==m and r['value']>=t for r in rows)) for t in (.5,.7)] for m in CONTROLS}
            best=max(CONTROLS,key=lambda m:tuple(counts[m]))
            design=hashlib.sha256((ROOT/'transfer_design.json').read_bytes()).hexdigest()
            (dest/'transfer_control.json').write_text(json.dumps(dict(baseline=best,b1=counts,design=design),indent=2)+'\n','utf8')
            print('B1 comparator',best,counts[best],flush=True)
        source=Source(fit_records(train,windows,boxes,annotations,f))
        r,a,ids=replay(test,source,windows,groups,seq,keys,times,boxes,scores,annotations,f)
        rows.extend(r);images.extend(a);record.extend(ids)
    csv_out(dest/'followup_regions.csv',rows)
    csv_out(dest/'followup_images.csv',images)
    write_ids(dest/'followup_ids.npz',record)
    print('Evaluated',len(images),'policy-frame combinations.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    main(parser.parse_args().out)
