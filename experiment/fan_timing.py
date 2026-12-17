"""Pair real 30- and 60-window runs on the first frame of each public series."""
import argparse
import json
from pathlib import Path
import platform
import time

from fan_sam import bank, build_sam2_t, cv2, HEAD_SHA, image, np, ROOT, sha, torch, WEIGHTS_SHA
from fan_geometry import HEIGHT, WIDTH
from window_response import inputs
from acquisition import emit, facility, Support
from selection import overlap, padded


def benchmark(weights, source, out):
    if sha(weights)!=WEIGHTS_SHA or sha(ROOT/'external/fan_b1_head.npz')!=HEAD_SHA:
        raise ValueError('Frozen weights differ.')
    torch.manual_seed(53053)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model=build_sam2_t(str(weights)).eval().requires_grad_(False)
    head=dict(np.load(ROOT/'external/fan_b1_head.npz',allow_pickle=False))
    g=dict(np.load(ROOT/'external/fan_geometry.npz',allow_pickle=False))
    b=dict(np.load(ROOT/'external/fan_candidates.npz',allow_pickle=False))
    blobs=json.loads((ROOT/'external/fan_rgb_blobs.json').read_text('utf8'))['hashes']
    _,_,_,_,groups,_,gt,win=inputs()
    sources=[]
    for i in np.flatnonzero(groups=='B1'):
        connected=overlap(win[i],gt[i])>0
        sources.extend(win[i][region] for region in connected.T)
    reference=Support(sources)
    data=[]
    for j in np.flatnonzero(g['frame']==1):
        s=int(g['series'][j])
        key=f'dataset{s}_01'
        if key != str(b['keys'][j]):
            raise ValueError('Frame alignment failed.')
        raw=image(source,f'dataset{s}/rgb/01',blobs)
        rgb=cv2.cvtColor(cv2.resize(raw,(WIDTH,HEIGHT),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
        w,p=g['windows'][j],g['points'][j]
        if s==1:
            bank(model,head,rgb,w[:1],p[:1],8)
        for n in ((60,30) if s==2 else (30,60)):
            reference.cache.clear()
            start=time.perf_counter()
            which=np.sort(facility(reference.similarity(w))[:30]) if n==30 else np.arange(60)
            scheduled=time.perf_counter()
            boxes,scores,enc,_=bank(model,head,rgb,w[which],p[which],8)
            chosen=emit(boxes,scores)
            delivered=padded(boxes[chosen],-1)
            elapsed=time.perf_counter()-start
            assert delivered.shape==(20,4)
            ids=(15*which[:,None]+np.arange(15)).ravel()
            measured_ids=ids[chosen]
            replay_ids=ids[emit(b['boxes'][j][ids],b['scores'][j][ids])]
            data.append(dict(key=key,windows=n,seconds=elapsed,encoder_seconds=enc,
                       scheduling_seconds=scheduled-start,boxes_changed=int(np.any(boxes!=b['boxes'][j][ids],axis=1).sum()),
                       max_score_change=float(np.max(abs(scores-b['scores'][j][ids]))),
                       identical_top20=bool(np.array_equal(measured_ids,replay_ids)),
                       output_ids=measured_ids.tolist(), replay_ids=replay_ids.tolist()))
            print(f'{key} {n} windows {elapsed:.2f} seconds',flush=True)
    info=dict(machine=platform.machine(),processor=platform.processor(),system=platform.system(),
              threads=4,chunk=8,torch=str(torch.__version__),dtype='float32',runs=data)
    out.write_text(json.dumps(info,indent=2)+'\n','utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT/'external/fan_timing.json')
    args=p.parse_args()
    benchmark(args.weights,args.source,args.out)
