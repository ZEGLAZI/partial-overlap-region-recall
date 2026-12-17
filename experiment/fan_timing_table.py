"""Verify the stored timing pairs against the main decision IDs and write their table."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyse import tex_out
from prefix_schedule import saved_lists

ROOT=Path(__file__).resolve().parent


def build(results,tables):
    log=json.loads((ROOT/'external/fan_timing.json').read_text('utf8'))
    records=saved_lists(results/'fan_ids.npz')
    timing={}
    for r in log['runs']:
        key,n=r['key'],r['windows']
        expected=records[key,'joint' if n==30 else 'all60'][1]
        assert np.array_equal(expected,r['replay_ids'])
        assert bool(np.array_equal(r['output_ids'],r['replay_ids']))==r['identical_top20']
        assert r['seconds']>=r['encoder_seconds']>0
        timing[key,n]=r
    expected_keys=[f'dataset{s}_01' for s in (1,2,3)]
    assert set(timing)=={(k,n) for k in expected_keys for n in (30,60)}
    row=[]
    for s,k in enumerate(expected_keys,1):
        a,b=timing[k,30],timing[k,60]
        row.append([s,f"{a['seconds']:.2f}",f"{b['seconds']:.2f}",
                    f"{100*(1-a['seconds']/b['seconds']):.1f}",
                    f"{a['encoder_seconds']:.2f}/{b['encoder_seconds']:.2f}",
                    f"{a['boxes_changed']}/{b['boxes_changed']}",
                    f"{sum(x==y for x,y in zip(a['output_ids'],a['replay_ids']))}/"
                    f"{sum(x==y for x,y in zip(b['output_ids'],b['replay_ids']))}"])
    tex_out(tables/'decision_fan_timing.tex',row)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    a=p.parse_args()
    build(a.out,a.tables)
