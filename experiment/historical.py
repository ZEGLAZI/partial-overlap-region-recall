"""Audit the crossed 22/31-descriptor contrast from recorded window utilities and geometry.

Annotation overlap is used only to recover historical hit indicators in this audit.
The ranking order was stored by the original estimators.
"""
from pathlib import Path
import argparse
import csv
import io
import zipfile

import numpy as np
from selection import overlap

ROOT=Path(__file__).resolve().parent
MODELS={'LEARNED_NO_AGREEMENT':22,'LEARNED_SHAPE':31}
CUTS=(.5,.7)
BUDGET=(5,10,20,50,60)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def extract(archives, old_data):
    frames=read(old_data/'pairs.csv')[:613]
    by_image={r['sequence']+'|'+r['timestamp']:i for i,r in enumerate(frames)}
    records=np.full((613,60,2,2),np.nan)
    with zipfile.ZipFile(archives/'CARD_REVIEW_LIGHT.zip') as ar:
        with ar.open('results/selected_utility.csv') as stream:
            for r in csv.DictReader(io.TextIOWrapper(stream,encoding='utf-8-sig')):
                model=MODELS.get(r['method'])
                if model is None or r['image_id'] not in by_image:
                    continue
                pos=by_image[r['image_id']],int(r['candidate']),int(model==31)
                assert np.isnan(records[pos]).all()
                records[pos]=[float(r['target_utility']),float(r['predicted_utility'])]
    assert np.isfinite(records).all()
    np.savez_compressed(ROOT/'inputs/historical_window_scores.npz',
                        keys=[r['key'] for r in frames],records=records)


def analyse(dest):
    with np.load(ROOT/'inputs/candidate_banks.npz',allow_pickle=False) as data:
        raw, gt, ptr=data['boxes'][:613],data['gt'],data['offsets']
    with np.load(ROOT/'inputs/historical_window_scores.npz',allow_pickle=False) as archive:
        records,keys=archive['records'],archive['keys']
    crossed=read(ROOT/'inputs/crossed_per_pair.csv')
    frames=read(ROOT.parent/'data/pairs.csv')[:613]
    assert list(keys)==[r['key'] for r in crossed]==[r['key'] for r in frames]
    rows=[]
    for i, key in enumerate(keys):
        target=gt[ptr[i]:ptr[i+1]]
        values=overlap(raw[i],target).reshape(60,15,len(target))
        best=values.max(axis=2)
        # Multiple candidate IDs can share the stored maximum IoU. Membership at
        # each threshold must agree for every compatible candidate and target.
        hit=np.zeros((2,60,len(target),2),dtype=bool)
        for m in range(2):
            for w in range(60):
                exact=values[w,np.abs(best[w]-records[i,w,m,0])<=2e-6]
                if not len(exact):
                    raise ValueError(f'No compatible historical candidate for {key}, window {w}')
                indicators=exact[:,:,None] >= CUTS
                if not np.all(indicators[0]==indicators):
                    raise ValueError(f'Ambiguous region membership for {key}, window {w}')
                hit[m,w]=indicators[0]
        common=dict(group=frames[i]['panel'],seq=frames[i]['sequence'],key=key)
        current=[dict(**common,gt=j) for j in range(len(target))]
        # Include the bank-only ceiling alongside the two retained-bank ceilings.
        for j in range(len(target)):
            for idx,cut in enumerate(CUTS):
                current[j][f'bank_{int(cut*100)}']=int(values[:,:,j].max()>=cut)
        for sel, local in enumerate((22,31)):
            geo=np.arange(60)
            for name, pos in [('geo',geo)]+[(str(d),np.argsort(-records[i,:,m,1],kind='stable')) for m,d in enumerate((22,31))]:
                maxima=np.logical_or.accumulate(hit[sel,pos],axis=0)
                for k in BUDGET:
                    for idx,cut in enumerate(CUTS):
                        field=f's{local}_r{name}_k{k}_t{int(cut*100)}'
                        for j in range(len(target)):
                            current[j][field]=int(maxima[k-1,j,idx])
                if name!='geo':
                    assert int(maxima[19,:,0].sum())==int(crossed[i][f'select{local}_rank{name}'])
        rows.extend(current)
    # Verify both selectors under geometric order and all archived primary 31/31
    # hit identities against independent per-region records at four budgets.
    lookup={(r['key'],int(r['gt'])):r for r in rows}
    keys_by_image={r['sequence']+'|'+r['timestamp']:r['key'] for r in frames}
    boundaries=[]
    def check_archive(item, field, r, cut, archived):
        if item[field]==archived:
            return
        if int(r['K'])!=5 or abs(float(r['best_iou'])-cut)>2e-7:
            raise ValueError(f'Historical membership differs away from a threshold: {r}')
        boundaries.append(dict(key=item['key'],gt=item['gt'],field=field,stored_iou=r['best_iou'],
                               threshold=cut,archived=int(archived),area_rule=item[field]))

    for r in read(ROOT.parent/'data/descriptor_by_region.csv'):
        if r['method'] in MODELS and int(r['K']) in BUDGET:
            item=lookup[keys_by_image[r['image_id']],int(r['gt_index'])]
            for cut in CUTS:
                check_archive(item,f"s{MODELS[r['method']]}_rgeo_k{r['K']}_t{int(cut*100)}",
                              r,cut,float(r['best_iou'])>=cut)
    for r in read(ROOT.parent/'data/ranking_by_region.csv'):
        if r['method']=='Learned localization-quality ranking':
            item=lookup[keys_by_image[r['image_id']],int(r['gt_index'])]
            for cut in CUTS:
                check_archive(item,f"s31_r31_k{r['K']}_t{int(cut*100)}",r,cut,int(r[f'hit{int(cut*100)}']))
    dest.mkdir(exist_ok=True,parents=True)
    assert len(boundaries)==2
    with (dest/'historical_boundary_cases.csv').open('w',newline='',encoding='utf8') as stream:
        out=csv.DictWriter(stream,fieldnames=boundaries[0].keys());out.writeheader();out.writerows(boundaries)
    with (dest/'historical_region_hits.csv').open('w',newline='',encoding='utf8') as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0].keys());out.writeheader();out.writerows(rows)
    print(f'Unambiguous per-region hits for {len(rows)} annotations and 73,560 within-window decisions.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',type=Path,help='Optional historical archive directory for rebuilding the compact utility input.')
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    opt=parser.parse_args()
    if opt.archives:
        extract(opt.archives,ROOT.parent/'data')
    analyse(opt.out)
