"""Measure per-decision tails and a balanced grid of changes in solver inputs."""
import argparse
import csv
import itertools
import json
import random
import time
from pathlib import Path

from block_check import PACKETS, ROOT, inputs, validate
from grid_controls import build, shapes, sweep

def tail(path):
    collection=PACKETS+[('MOT15-hundredth','v2/mot15_full/packet.json','v2/mot15_full/witnesses.json')]
    with path.open('w',encoding='utf8',newline='') as f:
        rows=csv.writer(f)
        rows.writerow(('packet','group','key','j','p','q','width','height','anchors','shapes','milliseconds'))
        for name,source,truth in collection:
            packet=json.loads((ROOT/source).read_text('utf8'))
            expected=json.loads((ROOT/truth).read_text('utf8'))
            index=iter(expected)
            for frame,t,d,pq,target in inputs(packet,expected):
                entry=next(index)
                assert entry['key']==frame['key'] and entry['witnesses']==target
                start=time.perf_counter_ns()
                result=sweep(frame,t,d,pq)
                elapsed=(time.perf_counter_ns()-start)/1e6
                assert result=={int(k):v for k,v in target.items()}
                rows.writerow((name,frame['group'],frame['key'],entry['j'],*pq,frame['width'],frame['height'],
                               len(frame['anchors']),len(shapes(frame,t)),round(elapsed,6)))
            print('Profiled',name,len(expected),'calls',flush=True)

def designs():
    # All layouts fit the smallest image. Extending the image adds origins on its right and bottom.
    for template in range(12):
        rng=random.Random(9261+template)
        x,y=rng.randint(22,42),rng.randint(17,35)
        target=[x,y,x+6,y+10]
        def rectangle():
            u,v=x+rng.randint(-12,10),y+rng.randint(-10,12)
            return [u,v,u+rng.randint(3,14),v+rng.randint(5,16)]
        anchors=[rectangle() for _ in range(20)]
        a=[rectangle() for _ in range(6)]
        b=[rectangle() for _ in range(6)]
        for width,side,r in itertools.product((96,192,384),(1,3,5),(2,8,20)):
            case=build(width,3*width//4,side,anchors[:r],a,b,target,100,(1,2))
            yield (template,width,side,len(shapes(*case[:2])),r),case

def grid(path):
    tests=list(designs())
    with path.open('w',encoding='utf8',newline='') as f:
        rows=csv.writer(f)
        rows.writerow(('template','width','min_side','shapes','anchors','repeat','mask','milliseconds'))
        expected={}
        for repeat in range(3):
            batch=tests.copy()
            random.Random(7032+repeat).shuffle(batch)
            for key,case in batch:
                start=time.perf_counter_ns()
                states=sweep(*case)
                elapsed=(time.perf_counter_ns()-start)/1e6
                validate(*case,states)
                if key not in expected:
                    expected[key]=states
                assert expected[key]==states
                rows.writerow((*key,repeat,sum(1<<int(k) for k in states),round(elapsed,6)))
    print(len(expected),'grid records, three passes',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    root=parser.parse_args().destination
    root.mkdir(exist_ok=False,parents=True)
    tail(root/'individual.csv')
    grid(root/'factorial.csv')
