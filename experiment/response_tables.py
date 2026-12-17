"""Verify exact NMS prefixes and compare region hits at matched query budgets."""
import argparse
from pathlib import Path
import numpy as np

from analyse import PANELS, LABEL, Paired, csv_out, read, tex_out
from transfer import select
from window_response import ROOT, METHODS


DISPLAY = dict(stereo='Stereo order', joint='Intersection coverage', direct='Direct-box coverage',
               dpp_intersection='Spatial DPP, intersections', dpp_direct='Spatial DPP, direct boxes',
               mmr_intersection='MMR, intersections (0.75)', response_single='Response, individual',
               mmr_response='MMR, response (0.75)', response_joint='Response, joint', all60='All 60')


def prefix(first, second):
    different = np.flatnonzero(first != second)
    return int(different[0]) if len(different) else len(first)


def audit_ids(root):
    with np.load(ROOT/'inputs/candidate_banks.npz', allow_pickle=False) as data:
        keys, group, seq, raw, scores = (data[z] for z in ('keys','groups','seq','boxes','scores'))
    with np.load(root/'response_ids.npz', allow_pickle=False) as data:
        record = {(k,m):(w[w>=0].astype(int),c.astype(int)) for k,m,w,c in
                  zip(*(data[z] for z in ('keys','methods','windows','ids')))}
    assert len(record) == len(keys)*len(METHODS)
    rows = []
    for i, key in enumerate(keys):
        full = record[key,'all60'][1]
        assert np.array_equal(full, select(raw[i], scores[i], np.arange(60)))
        owners = full//15
        minimal = np.unique(owners)
        assert len(minimal)*15 >= 20
        assert np.array_equal(full, select(raw[i], scores[i], minimal))
        for m in METHODS:
            if m == 'all60':
                continue
            windows, reduced = record[key,m]
            have = np.isin(owners, windows)
            first_missing = np.flatnonzero(~have)
            promised = int(first_missing[0]) if len(first_missing) else len(full)
            actual = prefix(full, reduced)
            if actual != promised:
                raise ValueError(f'Prefix mismatch for {key} {m}.')
            rows.append(dict(group=group[i],seq=seq[i],key=key,method=m,owners=len(minimal),
                             owners_queried=int(np.isin(minimal, windows).sum()),prefix=actual,
                             shared_outputs=len(set(full)&set(reduced))))
    csv_out(root/'response_prefix.csv',rows)
    return rows


def table(root, tables):
    rows=read(root/'response_regions.csv')
    historical=read(root/'followup_regions.csv')
    ref={(r['key'],int(r['gt']),r['method']):float(r['value']) for r in historical}
    external=read(root/'external_direct_regions.csv')
    for r in external:
        ref[r['key'],int(r['region']),'joint']=float(r['intersection_iou'])
        ref[r['key'],int(r['region']),'direct_greedy']=float(r['direct_iou'])
    for r in rows:
        for m, old in [('stereo','stereo'),('joint','joint'),('direct','direct_greedy'),('all60','all60')]:
            if abs(float(r[m])-ref[r['key'],int(r['gt']),old])>1e-12:
                raise ValueError(f'Historical control mismatch {r["key"]} {m}')
    checks=Paired(rows)
    paired=[]
    counts=[]
    seqs=[]
    for group in PANELS:
        subset=[r for r in rows if r['group']==group]
        sequences=sorted({r['seq'] for r in subset})
        largest=max(sequences,key=lambda s:sum(r['seq']==s for r in subset))
        for t in (.5,.7):
            def reached(r,m):
                return float(r[m])>=t
            for m in METHODS:
                a=np.array([reached(r,m) for r in subset])
                b=np.array([reached(r,'all60') for r in subset])
                counts.append(dict(group=group,method=m,threshold=t,regions=len(a),hits=int(a.sum()),
                                   full=int(b.sum()),common=int((a&b).sum()),full_only=int((~a&b).sum()),
                                   reduced_only=int((a&~b).sum())))
            for m,other in [('response_joint','direct'),('response_joint','response_single'),
                            ('response_joint','mmr_response'),('joint','mmr_intersection'),
                            ('joint','dpp_intersection'),('direct','dpp_direct'),
                            ('joint','all60'),('response_joint','all60')]:
                paired.append(checks.contrast(group,m,other,reached,threshold=t))
                for s in sequences:
                    same=[r for r in subset if r['seq']==s]
                    a=np.array([reached(r,m) for r in same])
                    b=np.array([reached(r,other) for r in same])
                    seqs.append(dict(group=group,seq=s,largest=int(s==largest),method=m,ref=other,
                                threshold=t,regions=len(a),hits=int(a.sum()),baseline=int(b.sum()),
                                gains=int((a&~b).sum()),losses=int((~a&b).sum())))
    csv_out(root/'response_counts.csv',counts)
    csv_out(root/'response_paired.csv',paired)
    csv_out(root/'response_sequences.csv',seqs)
    profiles=audit_ids(root)
    indexed={(r['group'],r['method'],r['threshold']):r for r in counts}
    tex_out(tables/'decision_response.tex',[[DISPLAY[m]]+
        [f"{indexed[g,m,.5]['hits']}/{indexed[g,m,.7]['hits']}" for g in PANELS] for m in METHODS])
    out=[]
    for g in PANELS:
        c=indexed[g,'joint',.5]
        frame=[z for z in profiles if z['group']==g and z['method']=='joint']
        out.append([LABEL[g],len(frame),c['common'],c['full_only'],c['reduced_only'],
                    int(np.median([z['owners'] for z in frame])),int(np.median([z['prefix'] for z in frame])),
                    sum(z['prefix']==20 for z in frame)])
    tex_out(tables/'decision_prefix.tex',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    args=p.parse_args()
    table(args.out,args.tables)
