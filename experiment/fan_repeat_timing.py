"""Repeat the full public-camera inference path starting with the two distributed PNG files."""
import argparse
import json
import platform
import time
from pathlib import Path

from fan_geometry import HEIGHT, WIDTH, propose
from fan_sam import bank, build_sam2_t, cv2, HEAD_SHA, image, np, ROOT, sha, torch, WEIGHTS_SHA
from acquisition import emit, facility, Support
from selection import overlap, padded
from window_response import inputs


def benchmark(source, weights, output):
    if sha(weights)!=WEIGHTS_SHA or sha(ROOT/'external/fan_b1_head.npz')!=HEAD_SHA:
        raise ValueError('Frozen weights differ')
    torch.manual_seed(53053)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model=build_sam2_t(str(weights)).eval().requires_grad_(False)
    head=dict(np.load(ROOT/'external/fan_b1_head.npz'))
    geom=dict(np.load(ROOT/'external/fan_geometry.npz'))
    banks=dict(np.load(ROOT/'external/fan_candidates.npz'))
    rgb_ids=json.loads((ROOT/'external/fan_rgb_blobs.json').read_text('utf8'))['hashes']
    disp_ids=json.loads((ROOT/'external/fan_blobs.json').read_text('utf8'))['hashes']
    _,_,_,_,groups,_,gt,win=inputs()
    sources=[]
    for i in np.flatnonzero(groups=='B1'):
        sources.extend(win[i][region] for region in (overlap(win[i],gt[i])>0).T)
    reference=Support(sources)
    def prepare(s):
        name=f'dataset{s}'
        raw=image(source,name+'/rgb/01',rgb_ids)
        disp=image(source,name+'/disp_tg/01',disp_ids)
        rgb=cv2.cvtColor(cv2.resize(raw,(WIDTH,HEIGHT),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
        w,p=propose(disp,s,1)
        return rgb,w,p
    rgb,w,p=prepare(1)
    bank(model,head,rgb,w[:1],p[:1],8)
    runs=[]
    for rep in range(3):
        for j in np.flatnonzero(geom['frame']==1):
            s=int(geom['series'][j])
            key=f'dataset{s}_01'
            for n in ((30,60) if (s+rep)%2 else (60,30)):
                reference.cache.clear()
                t0=time.perf_counter()
                rgb,w,p=prepare(s)
                t1=time.perf_counter()
                which=np.sort(facility(reference.similarity(w))[:30]) if n==30 else np.arange(60)
                boxes,scores,_,_=bank(model,head,rgb,w[which],p[which],8)
                chosen=emit(boxes,scores)
                delivered=padded(boxes[chosen],-1)
                t2=time.perf_counter()
                assert np.array_equal(w,geom['windows'][j]) and np.array_equal(p,geom['points'][j])
                assert key==banks['keys'][j] and delivered.shape==(20,4)
                ids=(15*which[:,None]+np.arange(15)).ravel()
                assert np.array_equal(ids[chosen],ids[emit(banks['boxes'][j][ids],banks['scores'][j][ids])])
                runs.append(dict(key=key,repetition=rep+1,windows=n,seconds=t2-t0,
                                 input_and_geometry_seconds=t1-t0,output_ids=ids[chosen].tolist()))
                output.write_text(json.dumps(dict(system=platform.platform(),processor=platform.processor(),
                      torch=str(torch.__version__),threads=4,chunk=8,runs=runs),indent=2)+'\n','utf8')
                print(f'{key} {rep+1}/3, {n} windows, {t2-t0:.2f} s',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    benchmark(args.source,args.weights,args.out)
