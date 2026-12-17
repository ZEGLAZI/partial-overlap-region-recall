"""Change only anchor order and IoU threshold in the second-camera comparison."""
import argparse
import json
from pathlib import Path
from analyse import csv_out,read,tex_out
from benchmark_ranking import evaluate,summarize
from paired_ranking import build_packet
from rectangle_bounds import ROOT

def reordered(packet,reverse,p,q):
    if not reverse:
        return dict(packet,iou_fraction=[p,q])
    frames=[]
    for frame in packet['frames']:
        targets=[dict(t,intersection_counts=t['intersection_counts'][::-1]) for t in frame['targets']]
        frames.append(dict(frame,anchors=frame['anchors'][::-1],targets=targets))
    return dict(packet,frames=frames,iou_fraction=[p,q])

def main(dest,tables):
    packet=json.loads((ROOT/'external/fan_overlap_only.json').read_text('utf8'))
    base=read(dest/'paired_ranking_bounds.csv')
    rows=[]; display=[]
    for p,q in ((1,2),(7,10)):
        previous_full=None
        _,truth=build_packet(dest,p,q)
        hits1=sum(code//2 for code in truth.values()); hits2=sum(code%2 for code in truth.values())
        for reverse in (False,True):
            ticket=reordered(packet,reverse,p,q)
            label='Reverse' if reverse else 'Original'
            diff=hits1-hits2; intervals=[]
            for n in range(21):
                if not reverse and (p,q)==(1,2):
                    a,b=int(base[n]['paired_low']),int(base[n]['paired_high'])
                else:
                    w=evaluate(ticket,n)
                    assert all(truth[key,j] in outcome for key,j,outcome in w)
                    value=summarize(w); a,b=value['minimum_extra_hits'],value['maximum_extra_hits']
                assert a<=diff<=b and (not intervals or intervals[-1][0]<=a<=b<=intervals[-1][1])
                intervals.append((a,b))
                rows.append(dict(threshold=f'{p/q:.2f}',order=label,anchors=n,targets=len(truth),
                                 paired_low=a,paired_high=b,first_hits=hits1,second_hits=hits2))
            if previous_full is not None: assert previous_full==intervals[-1]
            previous_full=intervals[-1]
            first=next((str(n) for n,(a,b) in enumerate(intervals) if a>0 or b<0),'None')
            interval=lambda pair: rf'\([{pair[0]},{pair[1]}]\)'
            display.append([f'{p/q:.2f}',label,first,interval(intervals[7]),
                            interval(intervals[-1]),f'{hits1}/{hits2}'])
    csv_out(dest/'paired_ranking_sensitivity.csv',rows)
    tex_out(tables/'decision_ranking_sensitivity.tex',display)
    print('Anchor order and threshold:',display,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    a=parser.parse_args()
    main(a.out,a.tables)
