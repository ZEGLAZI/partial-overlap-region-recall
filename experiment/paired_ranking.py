"""Exact shared-annotation ranking at every prefix of the original full-budget predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
from analyse import csv_out,read,tex_out
from overlap_bounds import area,common
from paired_rectangles import paired_rectangles,decision_codes
from benchmark_ranking import evaluate,summarize
from prefix_schedule import saved_lists
from rectangle_bounds import ROOT
from selection import padded

def verify_tiny():
    width,height=5,4
    rect=np.array([(x,y,u,v) for x in range(width) for u in range(x+1,width+1)
                  for y in range(height) for v in range(y+1,height+1)])
    ar=area(rect)
    rng=np.random.default_rng(202612)
    for t in ((1,2),(7,10),(1,1)):
        for na,nd,ns,side in ((0,3,2,1),(2,5,4,1),(3,2,0,1),(2,0,3,1),(2,3,2,2)):
            f=rect[rng.choice(len(rect),na,False)]
            d=rect[rng.choice(len(rect),nd,False)];s=rect[rng.choice(len(rect),ns,False)]
            ms=common(f,rect)
            codes=np.array([decision_codes(g,(d,s),*t) for g in rect])
            admissible=((rect[:,2:]-rect[:,:2])>=side).all(axis=1)
            for i in np.flatnonzero(admissible)[::4]:
                fits=admissible&(ar==ar[i])&(ms==ms[:,i,None]).all(axis=0)
                outcomes=paired_rectangles(width,height,side,int(ar[i]),f,ms[:,i],d,s,*t)
                assert set(outcomes)==set(codes[fits])
    try:
        paired_rectangles(3,3,1,1,[[0,0,3,3]],[0],[],[])
    except ValueError as exc:
        assert 'no rectangle' in str(exc)
    else:
        raise AssertionError('The incompatible record must be detected')


def build_packet(dest,p=1,q=2):
    g=dict(np.load(ROOT/'external/fan_geometry.npz'))
    bank=dict(np.load(ROOT/'external/fan_candidates.npz'))
    plans=saved_lists(dest/'fan_ids.npz')
    controls=[dict(np.load(ROOT/f'external/fan_{name}.npz')) for name in ('disparity','selective')]
    packet=dict(width=1280,height=1282,min_side=13,iou_fraction=[p,q],first_method='disparity components',
                second_method='Selective Search',coordinate_system='integer, half-open xyxy',frames=[])
    observed={}
    for i,k in enumerate(bank['keys']):
        if not g['primary'][i]: continue
        f=padded(bank['boxes'][i],-1)[plans[k,'all60'][1]]
        gt=g['boxes'][g['offsets'][i]:g['offsets'][i+1]]
        sizes=area(gt);meas=common(f,gt)
        queries=[o['boxes'][o['offsets'][i]:o['offsets'][i+1]].astype(int) for o in controls]
        assert all(o['keys'][i]==k for o in controls)
        targets=[dict(area=int(size),intersection_counts=meas[:,j].tolist()) for j,size in enumerate(sizes)]
        packet['frames'].append(dict(key=str(k),anchors=f.tolist(),targets=targets,
                        first_list=queries[0].tolist(),second_list=queries[1].tolist()))
        for j,target in enumerate(gt):
            observed[str(k),j]=decision_codes(target,queries,p,q)
    return packet,observed


def run(dest,tables,export=False):
    verify_tiny()
    packet_path=ROOT/'external/fan_overlap_only.json'
    reference,observed=build_packet(dest)
    if export:
        packet_path.write_text(json.dumps(reference,separators=(',',':'))+'\n','utf8')
    packet=json.loads(packet_path.read_text('utf8'))
    assert packet==reference
    rows=[]
    previous={k:set(range(4)) for k in observed}
    for n in range(21):
        # This call has access only to the same fields as an external evaluator.
        witnesses=evaluate(packet,n)
        for k,j,w in witnesses:
            patterns=sorted(w)
            assert set(patterns)<=previous[k,j] and observed[k,j] in patterns
            previous[k,j]=set(patterns)
            rows.append(dict(key=k,component=j,anchors=n,codes=' '.join(map(str,patterns)),
                observed=observed[k,j],witnesses=json.dumps([list(map(int,w[c])) for c in patterns],separators=(',',':'))))
    csv_out(dest/'paired_ranking_witnesses.csv',rows)
    summary=[]
    marginal={(int(v['anchors']),v['method'],v['key'],int(v['component'])):v['status']
              for v in read(dest/'other_readout_bounds.csv')}
    for n in range(21):
        rr=[v for v in rows if v['anchors']==n]
        lower=upper=da=db=sa=sb=truth=0
        for v in rr:
            codes=list(map(int,v['codes'].split()))
            d=[x//2 for x in codes];s=[x%2 for x in codes]
            delta=[a-b for a,b in zip(d,s)]
            lower+=min(delta);upper+=max(delta)
            da+=min(d);db+=max(d);sa+=min(s);sb+=max(s)
            truth+=v['observed']//2-v['observed']%2
            if n in (2,20):
                for name,vals in [('disparity',d),('selective',s)]:
                    check='hit' if min(vals) else ('ambiguous' if max(vals) else 'miss')
                    assert check==marginal[n,name,v['key'],v['component']]
        assert len(rr)==64 and da-sb<=lower<=truth<=upper<=db-sa
        summary.append(dict(anchors=n,targets=len(rr),first_low=da,first_high=db,second_low=sa,second_high=sb,
                            marginal_low=da-sb,marginal_high=db-sa,paired_low=lower,paired_high=upper,observed=truth))
    assert all(a['paired_low']<=b['paired_low'] and a['paired_high']>=b['paired_high']
               for a,b in zip(summary,summary[1:]))
    csv_out(dest/'paired_ranking_bounds.csv',summary)
    first=next((v['anchors'] for v in summary if v['paired_low']>0),None)
    def interval(a,b): return rf'\([{a},{b}]\)'
    tex_out(tables/'decision_ranking_path.tex',[[v['anchors'],interval(v['first_low'],v['first_high']),
            interval(v['second_low'],v['second_high']),interval(v['marginal_low'],v['marginal_high']),
            interval(v['paired_low'],v['paired_high'])] for v in summary])
    print('First strictly ordered prefix:',first,'; selected intervals:',[summary[n] for n in (0,2,5,10,20)],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    p.add_argument('--export',action='store_true',help='Rebuild the public input packet')
    a=p.parse_args()
    run(a.out,a.tables,a.export)
