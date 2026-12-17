"""Export the two rounded records directly from pycocotools' bounding-box IoU matrices."""
import argparse
from importlib.metadata import version
from itertools import chain
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from precision_export import ROOT, crack_frames, dump, mot_frames, road_frames


def xywh(box):
    a,b,c,d = map(int,box)
    return [a,b,c-a,d-b]


def run(archive, cracks, dest):
    source = list(chain(road_frames(), mot_frames(archive), crack_frames(cracks)))
    images, annotations, detections = [], [], [[], [], []]
    for i, (_, _, _, width,height,_,anchors,first,second,targets) in enumerate(source,1):
        images.append(dict(id=i, width=width, height=height))
        for box in targets:
            bbox = xywh(box)
            annotations.append(dict(id=len(annotations)+1,image_id=i,category_id=1,
                                    bbox=bbox,area=bbox[2]*bbox[3],iscrowd=0))
        for outputs, records in zip((anchors,first,second),detections):
            for rank, box in enumerate(outputs):
                records.append(dict(image_id=i,category_id=1,bbox=xywh(box),score=1./(rank+1)))
    gt = COCO()
    gt.dataset = dict(info={},images=images,annotations=annotations,categories=[dict(id=1,name='region')])
    gt.createIndex()
    matrices = []
    for dt in detections:
        evaluator = COCOeval(gt,gt.loadRes(dt),'bbox')
        evaluator.params.maxDets = [1,10,20]
        evaluator.params.iouThrs = np.array([0.5,0.7])
        evaluator.evaluate()
        matrices.append(evaluator.ious)
    # Construct every output from the component matrices + target areas, without reading exact counts.
    packets = {n:{'scale':n,'frames':[]} for n in (100,10)}
    counters = dict(frames=len(source),targets=len(annotations),reference_IoUs=0,query_IoUs=0,
                    direct_binary_checks=0)
    keys = json.loads((ROOT/'precision_inputs/direct_decisions.json').read_text('utf8'))
    direct = {(r['key'],r['j']):r['codes'] for r in keys}
    for i,(group,seq,key,width,height,side,anchors,first,second,_) in enumerate(source,1):
        regions = gt.imgToAnns[i]
        grids = [np.asarray(c[i,1]).reshape(len(b),len(regions)) for c,b in zip(matrices,(anchors,first,second))]
        counters['reference_IoUs'] += grids[0].size
        counters['query_IoUs'] += grids[1].size+grids[2].size
        meta = dict(group=group,sequence=seq,key=key,width=width,height=height,min_side=side,
                    anchors=np.asarray(anchors).tolist(),first=np.asarray(first).tolist(),second=np.asarray(second).tolist())
        for scale,packet in packets.items():
            saved = np.floor(scale * grids[0] + 0.5).astype(np.int64)
            targets = [dict(area=r['area'],values=saved[:,j].tolist()) for j,r in enumerate(regions)]
            packet['frames'].append(dict(meta,targets=targets))
        for ti,tau in enumerate((0.5,0.7)):
            hits = [np.any(m>=tau,axis=0) for m in grids[1:]]
            codes = 2*hits[0]+hits[1]
            assert all(int(c)==direct[key,j][ti] for j,c in enumerate(codes))
            counters['direct_binary_checks'] += 2*len(codes)
    dest.mkdir(parents=True,exist_ok=True)
    for scale,packet in packets.items():
        file = f'overlap_{scale}.json'
        dump(dest/file,packet)
        if packet != json.loads((ROOT/'precision_inputs'/file).read_text('utf8')):
            raise ValueError(f'Native matrix export differs for scale {scale}')
    counters['pycocotools'] = version('pycocotools')
    dump(dest/'coco_check.json',counters)
    print(counters)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mot17_labels',type=Path)
    parser.add_argument('crackforest_frames',type=Path)
    parser.add_argument('destination',type=Path)
    args = parser.parse_args()
    run(args.mot17_labels,args.crackforest_frames,args.destination)
