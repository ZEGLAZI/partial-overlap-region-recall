"""Reproduce the main prefix panel and enumerate every solution of the illustrated record."""
import argparse
import json
from pathlib import Path
import numpy as np
from analyse import read,tex_out
from anchor_prefixes import count_rectangles
from paired_rectangles import evaluate_record
from rectangle_bounds import ROOT

def check_example():
    r=json.loads((ROOT/'examples/shared_rectangle.json').read_text('utf8'))
    a=np.asarray(r['anchors'])
    counts=np.asarray(r['intersection_counts'])
    answers=evaluate_record(r)['attainable']
    expected={(1,1,3,3):(True,True),(2,1,4,3):(True,False)}
    assert {tuple(row['witness']):(row['first_hit'],row['second_hit']) for row in answers}==expected
    for key,status in [('first_list','hit'),('second_list','ambiguous')]:
        assert count_rectangles(a,np.asarray(r[key]),r['target_area'],counts,width=r['width'],
                                height=r['height'],side=r['min_side'])==(2,status)

def main(dest,tables):
    check_example()
    src=read(dest/'anchor_prefix_regions.csv')
    rows=[]
    for n in (0,2,5,10,20):
        cases=[v for v in src if v['group']!='FAN' and int(v['anchors'])==n]
        assert len(cases)==849
        hits=sum(v['status']=='hit' for v in cases)
        misses=sum(v['status']=='miss' for v in cases)
        unique=sum(int(v['compatible'])==1 for v in cases)
        assert all(v['status']!='ambiguous' for v in cases if int(v['compatible'])==1)
        rows.append([n,hits,misses,hits+misses,unique,hits+misses-unique])
    tex_out(tables/'decision_anchor_main.tex',rows)
    print('CARD prefix identification:',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    args=p.parse_args()
    main(args.out,args.tables)
