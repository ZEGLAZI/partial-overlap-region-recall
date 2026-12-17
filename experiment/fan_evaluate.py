"""Transfer the German window selectors to the published stereo pothole series."""
import argparse
from pathlib import Path
import numpy as np

from analyse import csv_out, tex_out
from response_tables import DISPLAY
from selection import overlap, padded
from transfer import fit_records, select, write_ids
from window_response import METHODS, ROOT, WindowResponse, inputs


def german_model():
    boxes, _, _, _, groups, _, annotations, w = inputs()
    return WindowResponse(fit_records(np.flatnonzero(groups=='B1'), w, boxes, annotations, -1))


def compare_outputs(dest, tables, geometry, bank, records):
    """Measure direct RGB/disparity controls and paired membership at the same output cap."""
    baselines = {m:dict(np.load(ROOT/f'external/fan_{m}.npz',allow_pickle=False))
                 for m in ('selective','disparity')}
    learned = ('stereo','joint','direct','response_joint','all60')
    mixed = ('joint_disparity','full_disparity','joint_selective')
    methods = ('selective','disparity',*learned,*mixed)
    selections = {(key,method):ids for key,method,_,ids in records}
    regions, frames, pools = [], [], []
    for i, key in enumerate(bank['keys']):
        lo,hi = geometry['offsets'][i:i+2]
        gt = geometry['boxes'][lo:hi]
        assert ((gt[:,2:]-gt[:,:2])>12).all()
        predictions = {}
        for m, source in baselines.items():
            assert source['keys'][i] == key
            start,end = source['offsets'][i:i+2]
            predictions[m] = source['boxes'][start:end]
        source=baselines['selective']
        start,end=source['pool_offsets'][i:i+2]
        available=source['pool'][start:end]
        for n in (20,450,900):
            v=overlap(available[:n],gt).max(axis=0,initial=0)
            pools.append(dict(key=key,series=int(geometry['series'][i]),primary=int(geometry['primary'][i]),
                        cap=n,actual=min(len(available),n),regions=len(gt),hits50=int((v>=.5).sum()),
                        hits70=int((v>=.7).sum())))
        cal = padded(bank['boxes'][i],-1)
        for m in learned:
            predictions[m] = cal[selections[key,m]]
        for name,base,extra in [('joint_disparity','joint','disparity'),
                                ('full_disparity','all60','disparity'),
                                ('joint_selective','joint','selective')]:
            add=predictions[extra][:10]
            predictions[name]=np.vstack((add,predictions[base][:20-len(add)]))
        for m in methods:
            p = predictions[m]
            assert len(p)<=20
            ious = overlap(p,gt)
            maximum = ious.max(axis=0,initial=0)
            info = dict(key=key,series=int(geometry['series'][i]),primary=int(geometry['primary'][i]),method=m)
            frames.append(dict(**info,outputs=len(p),gt=len(gt)))
            for j,u in enumerate(maximum):
                regions.append(dict(**info,component=j+1,final_iou=float(u)))
    csv_out(dest/'fan_output_regions.csv',regions)
    csv_out(dest/'fan_output_frames.csv',frames)
    csv_out(dest/'fan_selective_pools.csv',pools)
    summaries=[]
    for subset in ('primary','all'):
        for s in (0,1,2,3):
            def included(r):
                return (subset=='all' or r['primary']) and (s==0 or r['series']==s)
            for m in methods:
                rr=[r for r in regions if r['method']==m and included(r)]
                ff=[r for r in frames if r['method']==m and included(r)]
                summaries.append(dict(subset=subset,series=s,method=m,frames=len(ff),components=len(rr),
                     outputs=sum(r['outputs'] for r in ff),hits50=sum(r['final_iou']>=.5 for r in rr),
                     hits70=sum(r['final_iou']>=.7 for r in rr)))
    csv_out(dest/'fan_output_counts.csv',summaries)
    idx={(r['subset'],r['series'],r['method']):r for r in summaries}
    tex_out(tables/'decision_fan_controls.tex',[
        [name,idx['primary',0,m]['outputs']]+[
            f"{idx[z,s,m]['hits50']}/{idx[z,s,m]['hits70']}" for z,s in
            [('primary',1),('primary',2),('primary',3),('primary',0),('all',0)]]
        for m,name in [('selective','Selective Search'),('disparity','Disparity components'),
                       ('joint','Intersection coverage'),('all60','All 60'),
                       ('joint_disparity','Coverage + disparity'),('full_disparity','All 60 + disparity'),
                       ('joint_selective','Coverage + Selective Search')]])
    ref={(r['key'],r['component']):r['final_iou'] for r in regions if r['method']=='all60'}
    paired=[]
    for subset in ('primary','all'):
        for m in methods:
            for t in (.5,.7):
                rr=[r for r in regions if r['method']==m and (subset=='all' or r['primary'])]
                a=np.array([r['final_iou']>=t for r in rr])
                b=np.array([ref[r['key'],r['component']]>=t for r in rr])
                paired.append(dict(subset=subset,method=m,threshold=t,regions=len(rr),
                      common=int((a&b).sum()),full_only=int((~a&b).sum()),other_only=int((a&~b).sum())))
    csv_out(dest/'fan_output_paired.csv',paired)


def run(dest, tables, points_only=False):
    dest.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    g = dict(np.load(ROOT/'external/fan_geometry.npz', allow_pickle=False))
    model = german_model()
    schedules, observations, records = [], [], []
    if not points_only:
        b = dict(np.load(ROOT/'external/fan_candidates.npz', allow_pickle=False))
    for i, (s, n) in enumerate(zip(g['series'], g['frame'])):
        key = f'dataset{s}_{n:02d}'
        orders = model.order(g['windows'][i])
        plans = {m: v[:60 if m=='all60' else 30] for m, v in orders.items()}
        assert all(len(set(v)) == len(v) for v in plans.values())
        chosen = {}
        if not points_only:
            assert str(b['keys'][i]) == key
            boxes, scores = b['boxes'][i], b['scores'][i]
            chosen = {m: select(boxes,scores,w) for m,w in plans.items()}
            for m, ids in chosen.items():
                assert len(set(ids))==20 and set(ids//15) <= set(plans[m])
                records.append((key,m,plans[m],ids))
        # Test annotations enter only after the schedules and box lists are fixed.
        lo, hi = g['offsets'][i:i+2]
        gt = g['boxes'][lo:hi]
        wh = gt[:,2:] - gt[:,:2]
        evaluable = (wh > 12).all(axis=1)
        iou = None if points_only else overlap(padded(boxes,-1), gt)
        for m, w in plans.items():
            native = set(g['point_components'][i,w].ravel()) - {0}
            schedules.append(dict(series=s,frame=n,primary=int(g['primary'][i]),key=key,
                                  method=m,windows=len(w),components=len(gt),box_targets=int(evaluable.sum()),
                                  frame_hit=int(bool(native)),component_hits=len(native)))
            for j in range(len(gt)):
                row = dict(series=s,frame=n,primary=int(g['primary'][i]),key=key,component=j+1,method=m,
                           touches=int(j+1 in native),box_target=int(evaluable[j]))
                if iou is not None:
                    row['final_iou']=float(iou[chosen[m],j].max())
                    owners=(15*w[:,None]+np.arange(15)).ravel()
                    row['bank_iou']=float(iou[owners,j].max())
                    assert row['final_iou'] <= row['bank_iou']
                observations.append(row)
    csv_out(dest/'fan_frames.csv',schedules)
    csv_out(dest/('fan_points.csv' if points_only else 'fan_regions.csv'),observations)
    if not points_only:
        write_ids(dest/'fan_ids.npz',records)
    summary=[]
    for subset in ('primary','all'):
        for s in (1,2,3,0):
            def include(r):
                return (subset=='all' or r['primary']) and (s==0 or r['series']==s)
            for m in METHODS:
                frames=[r for r in schedules if r['method']==m and include(r)]
                rr=[r for r in observations if r['method']==m and include(r)]
                valid=[r for r in rr if r['box_target']]
                a=dict(subset=subset,series=s,method=m,frames=len(frames),
                       positive_frames=sum(r['components']>0 for r in frames),components=len(rr),
                       point_frames=sum(r['frame_hit'] for r in frames),
                       point_components=sum(r['touches'] for r in rr),box_targets=len(valid))
                if not points_only:
                    for t,z in ((.5,'50'),(.7,'70')):
                        a['final'+z]=sum(r['final_iou']>=t for r in valid)
                        a['bank'+z]=sum(r['bank_iou']>=t for r in valid)
                summary.append(a)
    csv_out(dest/('fan_point_summary.csv' if points_only else 'fan_counts.csv'),summary)
    if not points_only:
        idx={(r['subset'],r['series'],r['method']):r for r in summary}
        out=[]
        for m in METHODS:
            p=idx['primary',0,m]
            full=idx['all',0,m]
            out.append([DISPLAY[m],p['point_frames'],p['point_components'],p['bank50'],
                        f"{p['final50']}/{p['final70']}",f"{full['final50']}/{full['final70']}"])
        tex_out(tables/'decision_fan.tex',out)
        rows=[]
        for s in (1,2,3):
            for subset in ('primary','all'):
                r=idx[subset,s,'joint']
                rows.append([s,'Published' if subset=='primary' else 'All',r['frames'],r['box_targets']]+
                    [f"{idx[subset,s,m]['final50']}/{idx[subset,s,m]['final70']}" for m in
                     ('stereo','joint','direct','response_joint','all60')])
        tex_out(tables/'decision_fan_series.tex',rows)
        compare_outputs(dest,tables,g,b,records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    p.add_argument('--points-only',action='store_true')
    a=p.parse_args()
    run(a.out,a.tables,a.points_only)
