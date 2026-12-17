"""Trace failed localizations and compare a two-stage selector and MMR weights at fixed budgets."""
import argparse
from collections import Counter
import numpy as np
from analyse import csv_out,read,tex_out,LABEL,PANELS
from acquisition import facility,Support
from prefix_schedule import saved_lists
from rectangle_bounds import ROOT
from selection import overlap,padded
from transfer import fit_records,select
from window_response import inputs,mmr


def suppression_order(raw,score,ids):
    pool=ids[np.argsort(-score[ids],kind='stable')]
    chosen=[]
    while len(pool):
        i=pool[0];chosen.append(i)
        pool=pool[overlap(raw[i],raw[pool])[0]<.45]
    return np.array(chosen)


def trace_series(dest,tables):
    g=dict(np.load(ROOT/'external/fan_geometry.npz'))
    b=dict(np.load(ROOT/'external/fan_candidates.npz'))
    saved=saved_lists(dest/'fan_ids.npz'); rows=[]
    for j,key in enumerate(b['keys']):
        full=b['boxes'][j]; score=b['scores'][j]
        gt=g['boxes'][g['offsets'][j]:g['offsets'][j+1]]
        windows,output=saved[key,'joint']
        ids=(np.sort(windows)[:,None]*15+np.arange(15)).ravel()
        accepted=suppression_order(full,score,ids)
        ordered=ids[np.argsort(-score[ids],kind='stable')]
        final=np.r_[accepted,ordered[~np.isin(ordered,accepted)]][:20]
        assert np.array_equal(final,output)
        iou=overlap(padded(full,-1),gt)
        touched=set(g['point_components'][j,windows].ravel())-{0}
        for c in range(len(gt)):
            good=iou[:,c]>=.5
            ranks=np.flatnonzero(good[accepted])+1
            if good[output].any(): state='hit'
            elif len(ranks): state='below_cut'
            elif good[ids].any(): state='suppressed'
            elif good.any(): state='outside_30'
            else: state='absent_60'
            rows.append(dict(key=key,series=int(g['series'][j]),primary=int(g['primary'][j]),component=c+1,
                        point_inside=int(c+1 in touched),cause=state,first_accepted=int(ranks[0]) if len(ranks) else 0))
    csv_out(dest/'fan_failure_trace.csv',rows)
    display=[]
    for subset in ('published','all'):
        for s in (1,2,3,0):
            rr=[v for v in rows if (subset=='all' or v['primary']) and (s==0 or v['series']==s)]
            count=Counter(v['cause'] for v in rr)
            display.append([subset,s or 'All',len(rr),sum(v['point_inside'] for v in rr)]+
                           [count[z] for z in ('absent_60','outside_30','suppressed','below_cut','hit')])
    tex_out(tables/'decision_failure_trace.tex',display)
    print('Failure trace',display)


def adaptive(windows,targets,raw,score,initial):
    """Make the second request after scoring only first-round masks (15+15 windows)."""
    generated=initial[:,None]*15+np.arange(15)
    best=generated[np.arange(len(initial)),np.argmax(score[generated],axis=1)]
    covered=overlap(raw[best],targets).max(axis=0)
    unused=np.setdiff1d(np.arange(len(windows)),initial)
    residual=np.maximum(overlap(windows[unused],targets)-covered,0)
    second=unused[facility(residual)[:15]]
    return np.r_[initial,second]


WEIGHTS=(.25,.50,.75,.90,1.)
def sensitivity(dest,tables):
    boxes,scores,keys,seq,groups,folds,gt,windows=inputs()
    fg=dict(np.load(ROOT/'external/fan_geometry.npz'))
    fb=dict(np.load(ROOT/'external/fan_candidates.npz'))
    fsaved=saved_lists(dest/'fan_ids.npz'); csaved=saved_lists(dest/'response_ids.npz')
    gt_fan=[fg['boxes'][a:z] for a,z in zip(fg['offsets'],fg['offsets'][1:])]
    rows=[]; fan_stages=[]
    def evaluate(group,key,primary,raw,score,win,regions,fold,saved,support,targets,point_ids=None):
        direct=facility(overlap(win,targets))
        assert np.array_equal(direct[:30],saved[key,'direct'][0])
        which=adaptive(win,targets,raw,score,direct[:15])
        policies={'adaptive':which,'direct':direct[:30]}
        qual=support.similarity(win).mean(axis=1)
        redundancy=overlap(win,win)
        for t in WEIGHTS:
            choice=mmr(qual,redundancy,t)[:30]
            if t==.75: assert np.array_equal(choice,saved[key,'mmr_intersection'][0])
            policies[f'{t:.2f}']=choice
        iou=overlap(padded(raw,fold),regions)
        for method,plan in policies.items():
            assert len(set(plan))==30
            out=select(raw,score,plan)
            values=iou[out].max(axis=0)
            rows.append(dict(group=group,key=key,primary=int(primary),method=method,regions=len(values),
                             hits50=int((values>=.5).sum()),hits70=int((values>=.7).sum())))
            if point_ids is not None and method not in ('adaptive','direct'):
                touched=set(point_ids[plan].ravel())-{0}
                ids=(np.sort(plan)[:,None]*15+np.arange(15)).ravel()
                fan_stages.append(dict(key=key,primary=int(primary),weight=method,point_frame=int(bool(touched)),
                    point_components=len(touched),bank50=int((iou[ids].max(axis=0)>=.5).sum()),
                    final50=int((values>=.5).sum()),final70=int((values>=.7).sum())))
    for fold in (0,1,2,3,4,-1):
        train=np.flatnonzero((groups=='B1')&((folds!=fold) if fold>=0 else True))
        test=np.flatnonzero((groups=='B1')&(folds==fold)) if fold>=0 else np.flatnonzero(groups!='B1')
        rec=fit_records(train,windows,boxes,gt,fold)
        targets=rec['train_gt']
        support=Support([a[b] for a,b in zip(rec['train_rect'],rec['train_close'])])
        for i in test:
            evaluate(groups[i],str(keys[i]),1,boxes[i],scores[i],windows[i],gt[i],fold,csaved,support,targets)
        if fold==-1:
            for i,key in enumerate(fb['keys']):
                evaluate('FAN',str(key),fg['primary'][i],fb['boxes'][i],fb['scores'][i],fg['windows'][i],
                         gt_fan[i],-1,fsaved,support,targets,fg['point_components'][i])
    csv_out(dest/'matched_prompt_controls.csv',rows)
    groups=(*PANELS,'Fan55','Fan67')
    def summarize(group,method):
        rr=[v for v in rows if v['method']==method and (v['group']==group or
            (v['group']=='FAN' and (group=='Fan67' or (group=='Fan55' and v['primary']))))]
        return sum(v['hits50'] for v in rr),sum(v['hits70'] for v in rr)
    best=max(WEIGHTS,key=lambda t:(summarize('B1',f'{t:.2f}')[0],-abs(t-.75),-t))
    csv_out(dest/'mmr_fan_stages.csv',fan_stages)
    def stage_row(weight):
        complete=[r for r in fan_stages if r['weight']==f'{weight:.2f}']
        published=[r for r in complete if r['primary']]
        assert len(published)==55 and len(complete)==67
        fields=['point_frame','point_components','bank50']
        final=lambda rr: '/'.join(str(sum(v[k] for v in rr)) for k in ('final50','final70'))
        return [sum(r[k] for r in published) for k in fields]+[final(published),final(complete)]
    assert stage_row(.75)==[53,56,53,'17/6','17/6']
    tex_out(tables/'decision_mmr_tuned_fan.tex',[[f'MMR, intersections ({best:.2f}, B1)',*stage_row(best)]])
    names=[(f'{t:.2f}',f'MMR {t:.2f}') for t in WEIGHTS]+[('direct','Direct, one stage'),('adaptive','Direct, two stages')]
    display=[[label]+[f'{a}/{b}' for a,b in [summarize(gr,method) for gr in groups]] for method,label in names]
    tex_out(tables/'decision_matched_prompts.tex',display)
    print('B1-selected weight',best,'controls',display)


if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    a=p.parse_args()
    trace_series(a.out,a.tables)
    sensitivity(a.out,a.tables)
