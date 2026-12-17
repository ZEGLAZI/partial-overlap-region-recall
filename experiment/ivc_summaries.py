"""Build the site comparison and check recorded benchmarks against the frozen selections."""
import argparse
import json
from pathlib import Path
import numpy as np
from analyse import read,tex_out,LABEL,PANELS
from rectangle_bounds import ROOT
from prefix_schedule import saved_lists

def site_table(dest,tables):
    c=read(dest/'response_counts.csv')
    fan=read(dest/'fan_counts.csv')
    rows=[]
    for group in (*PANELS,'Fan55'):
        values=[]
        for m in ('joint','direct','stereo','all60'):
            if group=='Fan55':
                a,=[v for v in fan if v['series']=='0' and v['subset']=='primary' and v['method']==m]
                total=int(a['components']); value=int(a['final50'])
            else:
                a,=[v for v in c if v['group']==group and float(v['threshold'])==.5 and v['method']==m]
                total=int(a['regions']); value=int(a['hits'])
            values.append(value)
        rows.append([LABEL.get(group,'Pothole, published'),total,*values])
    tex_out(tables/'decision_site_comparison.tex',rows)

def times(dest,tables):
    ids=saved_lists(dest/'fan_ids.npz')
    runs=json.loads((ROOT/'external/fan_repeat_times.json').read_text('utf8'))['runs']
    record={(a['key'],a['repetition'],a['windows']):a for a in runs}
    expected=[(f'dataset{s}_01',i,n) for s in (1,2,3) for i in (1,2,3) for n in (30,60)]
    assert len(record)==len(runs)==18 and set(record)==set(expected)
    for k,i,n in expected:
        a=record[k,i,n]
        assert a['seconds']>a['input_and_geometry_seconds']>0
        assert np.array_equal(a['output_ids'],ids[k,'joint' if n==30 else 'all60'][1])
    rows=[];halves=[];full=[];savings=[]
    for s in (1,2,3):
        h=np.array([record[f'dataset{s}_01',i,30]['seconds'] for i in (1,2,3)])
        f=np.array([record[f'dataset{s}_01',i,60]['seconds'] for i in (1,2,3)])
        front=[record[f'dataset{s}_01',i,n]['input_and_geometry_seconds'] for i in (1,2,3) for n in (30,60)]
        d=100*(1-h/f)
        halves.extend(h);full.extend(f);savings.extend(d)
        rows.append([s,*[f'{z:.2f}' for z in (np.median(front),np.median(h),np.median(f))],
                     f'{min(d):.1f}--{max(d):.1f}'])
    tex_out(tables/'decision_repeat_table.tex',rows)
    sentence=('Starting from the published RGB and transformed-disparity files, the three paired repetitions '
              'on the first frame of each series took median times of '
              +f'{np.median(halves):.1f}\\,s for thirty windows and {np.median(full):.1f}\\,s for sixty. '
              +f'The nine paired time reductions ranged from {min(savings):.1f}\\% to {max(savings):.1f}\\% (Table~S49).')
    (tables/'decision_repeat_text.tex').write_text(sentence+'\n','utf8')
    at=json.loads((ROOT/'external/anchor_times.json').read_text('utf8'))['rows']
    prefix=read(dest/'anchor_prefix_regions.csv')
    expected={(x['group'],x['key'],int(x['component']),int(x['anchors'])) for x in prefix if int(x['anchors'])}
    assert {(g,k,i,n) for g,k,i,n,_ in at}==expected and len(at)==len(expected)
    ms=np.array([t*1000 for g,k,i,n,t in at if g!='FAN' and n==20])
    assert (ms>0).all() and len(ms)==849
    (tables/'decision_count_time.tex').write_text(
         f'{np.median(ms):.1f}\\,ms (median), {np.percentile(ms,90):.1f}\\,ms (90th percentile) '
         f'and {ms.max():.1f}\\,ms (maximum)'+'\n','utf8')
    print(sentence)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    p.add_argument('--sites-only',action='store_true')
    a=p.parse_args()
    site_table(a.out,a.tables)
    if not a.sites_only: times(a.out,a.tables)
