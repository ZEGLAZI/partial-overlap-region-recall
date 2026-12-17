"""Certify a reduced list from full-list target intersections and target area alone."""
import argparse
from pathlib import Path
import numpy as np

from analyse import csv_out, tex_out, LABEL, PANELS
from prefix_schedule import saved_lists
from selection import padded


ROOT=Path(__file__).resolve().parent
IMAGE_AREA=1280*1282


from rectangle_geometry import area,common


def bounds(full,reduced,g_area,full_target,domain_area=IMAGE_AREA):
    """Bounds use no target corners or intersections with the reduced candidates."""
    f_area=area(full)[:,None,None]
    r_area=area(reduced)[None,:,None]
    p=common(full,reduced)[:,:,None]
    q=r_area-p
    a=np.asarray(full_target,dtype=np.int64)[:,None,:]
    b=g_area[None,None,:]-a
    lower=np.maximum(0,a-(f_area-p))+np.maximum(0,b-(domain_area-f_area-q))
    upper=np.minimum(a,p)+np.minimum(b,q)
    return lower.max(axis=0),upper.min(axis=0)


def verify_finite_image():
    """Test sharpness, including outside-anchor capacity, against all 64 binary masks."""
    pixels=np.array([(x,y) for y in range(2) for x in range(3)])
    masks=((np.arange(64)[:,None]>>np.arange(6))&1).astype(int)
    sizes=masks.sum(axis=1)
    rectangles=np.array([(a,b,c,d) for a in range(3) for c in range(a+1,4)
                         for b in range(2) for d in range(b+1,3)])
    membership=np.array([((pixels>=r[:2])&(pixels<r[2:])).all(axis=1) for r in rectangles])
    intersections=membership@masks.T
    for i,f in enumerate(rectangles):
        test=intersections[i]
        for j,r in enumerate(rectangles):
            low,high=bounds(f[None],r[None],sizes,test[None],6)
            for size,n in set(zip(sizes.tolist(),test.tolist())):
                group=(sizes==size)&(test==n)
                tt=intersections[j,group]
                assert (low[0,group]==tt.min()).all() and (high[0,group]==tt.max()).all()


def reached(intersection,r_area,g_area,p,q):
    return ((p+q)*intersection>=p*(r_area[:,None]+g_area[None,:])).any(axis=0)


def metric_decisions(full,reduced,g_area,full_target,p,q):
    """Triangle and reverse triangle inequalities for Jaccard distance, using integer fractions."""
    inter=common(full,reduced)[:,:,None]
    union=area(full)[:,None,None]+area(reduced)[None,:,None]-inter
    fa=full_target[:,None,:]
    fu=area(full)[:,None,None]+g_area[None,None,:]-fa
    den=union*fu
    v,w=fa*union,inter*fu
    h=(q*(v+w-den)>=p*den).any(axis=(0,1))
    m=(q*(den-abs(v-w))<p*den).any(axis=0).all(axis=0)
    return h,m


def audit(keys,groups,primary,fo,raw,targets,records):
    rows=[]
    for i,k in enumerate(keys):
        boxes=padded(raw[i],int(fo[i]))
        full=boxes[records[k,'all60'][1]]
        reduced=boxes[records[k,'joint'][1]]
        gt=targets[i]
        if not len(gt):
            continue
        g_area=area(gt)
        a=common(full,gt)
        lo,hi=bounds(full,reduced,g_area,a)
        truth=common(reduced,gt)  # Independent check after the interval is computed.
        if (lo>truth).any() or (hi<truth).any():
            raise ValueError(f'Invalid bound for {k}.')
        exact=(full[:,None,:]==reduced[None,:,:]).all(axis=2).any(axis=1)
        for p,q in ((1,2),(7,10)):
            full_hit=reached(a,area(full),g_area,p,q)
            identical=reached(a[exact],area(full[exact]),g_area,p,q)
            actual=reached(truth,area(reduced),g_area,p,q)
            positive=reached(lo,area(reduced),g_area,p,q)
            negative=~reached(hi,area(reduced),g_area,p,q)
            mh,mm=metric_decisions(full,reduced,g_area,a,p,q)
            assert not (positive&negative).any() and not (identical&~positive).any()
            assert not (mh&~positive).any() and not (mm&~negative).any()
            for j in range(len(gt)):
                rows.append(dict(group=groups[i],key=k,primary=int(primary[i]),component=j,
                     threshold=p/q,full_hit=int(full_hit[j]),shared_box_hit=int(identical[j]),
                     reduced_hit=int(actual[j]),proved_hit=int(positive[j]),proved_miss=int(negative[j]),
                     metric_hit=int(mh[j]),metric_miss=int(mm[j])))
    return rows


def run(dest,tables):
    verify_finite_image()
    with np.load(ROOT/'inputs/candidate_banks.npz',allow_pickle=False) as d:
        keys,groups,folds,boxes,gt,ptr=(d[k] for k in ('keys','groups','folds','boxes','gt','offsets'))
    rows=audit(keys,groups,np.ones(len(keys)),np.where(groups=='B1',folds,-1),boxes,
               [gt[a:b] for a,b in zip(ptr,ptr[1:])],saved_lists(dest/'response_ids.npz'))
    g=dict(np.load(ROOT/'external/fan_geometry.npz',allow_pickle=False))
    b=dict(np.load(ROOT/'external/fan_candidates.npz',allow_pickle=False))
    rows+=audit(b['keys'],['FAN']*len(b['keys']),g['primary'],np.full(len(b['keys']),-1),b['boxes'],
                [g['boxes'][a:z] for a,z in zip(g['offsets'],g['offsets'][1:])],saved_lists(dest/'fan_ids.npz'))
    csv_out(dest/'overlap_bound_regions.csv',rows)
    counts=[]
    for group in (*PANELS,'CARD','Fan55','Fan67'):
        for t in (.5,.7):
            a=[r for r in rows if r['threshold']==t and (r['group']==group or (group=='CARD' and r['group'] in PANELS)
                   or (group in ('Fan55','Fan67') and r['group']=='FAN' and (group=='Fan67' or r['primary'])))]
            counts.append(dict(group=group,threshold=t,regions=len(a),
                reduced_hits=sum(r['reduced_hit'] for r in a),coordinate_hit=sum(r['shared_box_hit'] for r in a),
                proved_hit=sum(r['proved_hit'] for r in a),proved_miss=sum(r['proved_miss'] for r in a),
                metric_hit=sum(r['metric_hit'] for r in a),metric_miss=sum(r['metric_miss'] for r in a),
                undecided=sum(not (r['proved_hit'] or r['proved_miss']) for r in a),
                common=sum(r['full_hit'] and r['reduced_hit'] for r in a),
                common_proved=sum(r['full_hit'] and r['proved_hit'] for r in a)))
    csv_out(dest/'overlap_bound_counts.csv',counts)
    labels={**LABEL,'CARD':'CARD, descriptive total','Fan55':'Pothole, published','Fan67':'Pothole, all'}
    tex_out(tables/'decision_overlap_bounds.tex',[
        [labels[r['group']],r['regions'],r['coordinate_hit'],f"{r['metric_hit']}/{r['metric_miss']}"]+
        [r[k] for k in ('proved_hit','proved_miss','undecided','reduced_hits')]
        for r in counts if r['threshold']==.5])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    a=p.parse_args()
    run(a.out,a.tables)
