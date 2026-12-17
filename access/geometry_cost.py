"""Time the construction of the public intervals. No annotations are loaded."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'experiment'),str(ROOT/'v2'),str(ROOT/'curator')]
from replay import Target,signed
SOURCES={'Pooled-MOT17':'curator/inputs','TUD-Campus':'curator/transfer',
         'TUD-Stadtmitte':'curator/transfer','ETH-Sunnyday':'v2/mot15_full',
         'KITTI-13':'v2/mot15_full','PETS09-S2L1':'v2/mot15_full'}
CASES=[(s,t) for s in SOURCES for t in ('1/2','7/10')]

def data(scope,filename):
    return json.loads((ROOT/SOURCES[scope]/filename).read_text('utf8'))

def selected(row,scope):
    return scope=='Pooled-MOT17' or row['sequence']==scope

def frames(scope):
    packet=data(scope,'packet.json')
    assert packet['scale']==100
    return [f for f in packet['frames'] if selected(f,scope)]

def archived(scope,t):
    return [(x['key'],x['j'],{int(k):v for k,v in x['witnesses'].items()})
            for x in data(scope,'witnesses.json') if selected(x,scope) and x['threshold']==t]

def checksum(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def interval(key,j,patterns):
    v=[signed(z) for z in patterns]
    return Target(key,j,min(v),max(v))

def geometry(ff,t,solve):
    p,q=map(int,t.split('/'))
    rows=[]
    items=[]
    for f in ff:
        for j,y in enumerate(f['targets']):
            z=solve(f['width'],f['height'],f['min_side'],y['area'],f['anchors'],
                    y['values'],f['first'],f['second'],100,(p,q))
            rows.append((f['key'],j,z))
            items.append(interval(f['key'],j,z))
    return rows,items

def main(dest,reps):
    import numpy as np
    from precision_geometry import solve
    dest.mkdir(parents=True,exist_ok=False)
    cpu=platform.processor()
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    meta=dict(system=platform.platform(),cpu=cpu,logical_cpus=os.cpu_count(),
              python=platform.python_version(),numpy=np.__version__,workers=1,
              measured_rounds=reps,discarded_rounds=1,clock='perf_counter_ns',
              MKL_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1)
    (dest/'geometry.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    panels={s:frames(s) for s in SOURCES}
    expected={a:checksum(archived(*a)) for a in CASES}
    with (dest/'geometry.csv').open('x',encoding='utf8',newline='') as h:
        w=csv.writer(h,lineterminator='\n')
        w.writerow(['scope','threshold','round','targets','elapsed_ns','sha256'])
        for k in range(reps+1):
            order=CASES[k%len(CASES):]+CASES[:k%len(CASES)]
            if k%2: order.reverse()
            for s,t in order:
                start=time.perf_counter_ns()
                rows,items=geometry(panels[s],t,solve)
                elapsed=time.perf_counter_ns()-start
                digest=checksum(rows)
                assert digest==expected[s,t],(s,t,digest)
                w.writerow([s,t,k,len(items),elapsed,digest])
                h.flush()
                print(k,s,t,len(items),round(elapsed/1e6,2),flush=True)
                del rows,items

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('--reps',type=int,default=5)
    a=p.parse_args()
    main(a.dest,a.reps)

