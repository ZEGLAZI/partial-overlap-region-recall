"""Fit two decision-preserving rank templates from B1, then score unqueried test frames."""
import argparse
from pathlib import Path
import numpy as np

from analyse import csv_out, tex_out, LABEL, PANELS
from response_tables import prefix
from selection import overlap, padded
from transfer import select


ROOT=Path(__file__).resolve().parent
METHODS=('stereo','joint','individual_loss','prefix_deletion','all60')


def first_occurrences(full):
    owners=full//15
    return np.where(owners[:,:,None]==np.arange(60),np.arange(20)[None,:,None],20).min(axis=1)


def fit(full):
    first=first_occurrences(full)
    active=np.ones(60,bool)
    remaining=np.full(len(first),20)
    initial=np.maximum(remaining[:,None]-first,0).sum(axis=0)
    individual=np.argsort(-initial,kind='stable')[:30]
    removed=[]
    for _ in range(30):
        losses=np.maximum(remaining[:,None]-first,0).sum(axis=0)
        eligible=np.flatnonzero(active)
        j=eligible[losses[eligible]==losses[eligible].min()][-1]
        remaining=np.minimum(remaining,first[:,j])
        active[j]=False
        removed.append(j)
    return np.sort(individual),np.flatnonzero(active)


def score_group(keys,groups,sequences,boxes,scores,annotations,folds,full,intersection,models,primary):
    frames=[]
    for i,k in enumerate(keys):
        fold=int(folds[i])
        ind,joint=models[fold]
        policies=dict(stereo=np.arange(30),joint=intersection[k],individual_loss=ind,
                      prefix_deletion=joint,all60=np.arange(60))
        outputs={m:select(boxes[i],scores[i],w) for m,w in policies.items()}
        assert np.array_equal(outputs['all60'],full[i])
        # All candidate IDs are fixed before the annotations are used.
        iou=overlap(padded(boxes[i],fold),annotations[i])
        for m,w in policies.items():
            ids=outputs[m]
            true_prefix=prefix(full[i],ids)
            absent=np.flatnonzero(~np.isin(full[i]//15,w))
            assert true_prefix==(int(absent[0]) if len(absent) else 20)
            hits=iou[ids].max(axis=0)
            frames.append(dict(key=k,group=groups[i],seq=sequences[i],primary=int(primary[i]),method=m,
                               prefix=true_prefix,shared=len(set(ids)&set(full[i])),regions=len(hits),
                               hits50=int((hits>=.5).sum()),hits70=int((hits>=.7).sum())))
    return frames


def saved_lists(file):
    with np.load(file,allow_pickle=False) as rec:
        return {(k,m):(w[w>=0].astype(int),c.astype(int)) for k,m,w,c in
                zip(*(rec[z] for z in ('keys','methods','windows','ids')))}


def run(dest,tables):
    with np.load(ROOT/'inputs/candidate_banks.npz',allow_pickle=False) as d:
        keys,groups,seq,boxes,scores,gt,ptr,folds=(d[k] for k in ('keys','groups','seq','boxes','scores','gt','offsets','folds'))
    record=saved_lists(dest/'response_ids.npz')
    full=np.array([record[k,'all60'][1] for k in keys])
    models={}
    templates=[]
    for f in (0,1,2,3,4,-1):
        train=(groups=='B1') & ((folds!=f) if f>=0 else True)
        ind,joint=fit(full[train])
        models[f]=(ind,joint)
        for m,w in [('individual_loss',ind),('prefix_deletion',joint)]:
            templates.append(dict(fold=f,training_pairs=int(train.sum()),method=m,
                                  ranks=' '.join(map(str,w.tolist()))))
    csv_out(dest/'prefix_templates.csv',templates)
    frames=score_group(keys,groups,seq,boxes,scores,[gt[a:b] for a,b in zip(ptr,ptr[1:])],
                       np.where(groups=='B1',folds,-1),full,{k:record[k,'joint'][0] for k in keys},models,np.ones(len(keys)))
    g=dict(np.load(ROOT/'external/fan_geometry.npz',allow_pickle=False))
    b=dict(np.load(ROOT/'external/fan_candidates.npz',allow_pickle=False))
    fan=saved_lists(dest/'fan_ids.npz')
    ff=np.array([fan[k,'all60'][1] for k in b['keys']])
    frames+=score_group(b['keys'],['FAN']*len(ff),[f"Fan {s}" for s in g['series']],b['boxes'],b['scores'],
              [g['boxes'][a:z] for a,z in zip(g['offsets'],g['offsets'][1:])],np.full(len(ff),-1),ff,
              {k:fan[k,'joint'][0] for k in b['keys']},models,g['primary'])
    csv_out(dest/'prefix_predictions.csv',frames)
    grouped={group:[r for r in frames if r['group']==group] for group in PANELS}
    external=[r for r in frames if r['group']=='FAN']
    grouped.update(Fan55=[r for r in external if r['primary']],Fan67=external)
    for s in range(1,4):
        grouped['FanSeries'+str(s)]=[r for r in external if r['primary'] and r['seq']==f'Fan {s}']
    counts,paired=[],[]
    for name,rows in grouped.items():
        by_method={}
        for m in METHODS:
            rr=[r for r in rows if r['method']==m]
            by_method[m]=rr
            counts.append(dict(group=name,method=m,frames=len(rr),regions=sum(r['regions'] for r in rr),
                       mean_prefix=np.mean([r['prefix'] for r in rr]),atleast5=sum(r['prefix']>=5 for r in rr),
                       complete=sum(r['prefix']==20 for r in rr),hits50=sum(r['hits50'] for r in rr),
                       hits70=sum(r['hits70'] for r in rr)))
        rr=by_method['prefix_deletion']
        other=by_method['individual_loss']
        assert [x['key'] for x in rr]==[x['key'] for x in other]
        s,inv=np.unique([x['seq'] for x in rr],return_inverse=True)
        diff=np.array([a['prefix']-b['prefix'] for a,b in zip(rr,other)])
        total=np.bincount(inv,weights=diff)
        size=np.bincount(inv)
        if name in PANELS:
            rng=np.random.default_rng(12122026)
            draws=rng.multinomial(len(s),[1/len(s)]*len(s),size=20000)
            lo,hi=np.percentile((draws@total)/(draws@size),[2.5,97.5])
        else:
            lo,hi='',''
        paired.append(dict(group=name,mean_difference=diff.mean(),lo=lo,hi=hi,up=int((total>0).sum()),
                           tied=int((total==0).sum()),down=int((total<0).sum())))
    csv_out(dest/'prefix_counts.csv',counts)
    csv_out(dest/'prefix_paired.csv',paired)
    idx={(r['group'],r['method']):r for r in counts}
    label={**LABEL,'Fan55':'Pothole, published','Fan67':'Pothole, all'}
    rows=[]
    for group in (*PANELS,'Fan55','Fan67'):
        a=idx[group,'prefix_deletion']
        rows.append([label[group],a['frames']]+[f"{idx[group,m]['mean_prefix']:.2f}" for m in METHODS[:-1]]
                    +[a['atleast5'],f"{a['hits50']}/{a['hits70']}"])
    tex_out(tables/'decision_prefix_schedule.tex',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    a=p.parse_args()
    run(a.out,a.tables)
