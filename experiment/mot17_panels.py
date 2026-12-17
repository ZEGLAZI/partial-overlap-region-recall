"""Build the two disjoint MOT17 samples from the official label release."""
import argparse
from pathlib import Path
import sys

import numpy as np
from precision_export import area, common, decision_codes, dump, encode, mot_frames, THRESHOLDS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'curator'))
import export_mot


def generate(archive, directory):
    frames, rounded, truth = [], [], []
    for group, seq, key, width, height, side, anchors, first, second, gt in mot_frames(archive):
        anchors, first, second, gt = [np.asarray(x,dtype=np.int64).reshape(-1,4)
                                      for x in (anchors,first,second,gt)]
        measured, target_area = common(anchors, gt), area(gt)
        sums = area(anchors)[:,None]+target_area
        meta = dict(group=group,sequence=seq,key=key,width=width,height=height,min_side=side,
                    anchors=anchors.tolist(),first=first.tolist(),second=second.tolist())
        for scale, dest in [(0,frames),(100,rounded)]:
            saved = encode(measured,sums,scale)
            targets = [dict(area=int(a),values=saved[:,j].tolist()) for j,a in enumerate(target_area)]
            dest.append(dict(meta,targets=targets))
        for j, box in enumerate(gt):
            codes = [int(decision_codes(box,(first,second),*t)) for t in THRESHOLDS]
            truth.append(dict(group=group,sequence=seq,key=key,j=j,codes=codes))
    assert len(frames)==35 and len(truth)==707
    directory.mkdir()
    dump(directory/'overlap_0.json',frames)
    dump(directory/'direct_decisions.json',truth)
    dump(directory/'overlap_100.json',dict(scale=100,frames=rounded))
    export_mot.convert(archive,directory,previous_dir=directory)
    (directory/'overlap_100.json').unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    generate(args.archive,args.out)
