"""Independent end-to-end timing control for MOT17 at IoU 0.50. No injected delays."""
import argparse
import csv
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
from geometry_cost import CASES,HERE,frames,geometry,checksum,archived
from service import read,measured,HEADER,QUIT
from precision_geometry import solve

S,T=CASES[0]
PROCEDURES=['full','early','width']
REPEATS=6

def run(dest):
    ff=frames(S)
    ids={f['key']:i for i,f in enumerate(ff)}
    target=dest/'integrated.csv'
    cmd=[sys.executable,'-B',str(HERE/'service.py'),'--owner',S,T]
    with target.open('x',encoding='utf8',newline='') as h,subprocess.Popen(
            cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            assert read(proc.stdout,1)==b'+'
            w=csv.writer(h,lineterminator='\n')
            w.writerow(['scope','threshold','method','round','checks','openings','box_bytes',
                        'round_trips','app_bytes','low','high','service_ns','integrated_ns','sha256'])
            for k in range(REPEATS+1):
                i=k%len(PROCEDURES)
                for m in PROCEDURES[i:]+PROCEDURES[:i]:
                    rows=items=allowed=None
                    start=time.perf_counter_ns()
                    if m=='width':
                        rows,items=geometry(ff,T,solve)
                        allowed={(key,j):set(z) for key,j,z in rows}
                    outcome=measured(proc,S,T,m,k-1,items,allowed,ids)
                    elapsed=time.perf_counter_ns()-start
                    w.writerow([S,T,m,k,*outcome,elapsed,checksum(rows) if rows else ''])
                    print(k,m,round(elapsed/1e6,3),flush=True)
                h.flush()
            proc.stdin.write(HEADER.pack(QUIT,0))
            proc.stdin.flush()
            assert proc.wait(timeout=45)==0
        finally:
            if proc.poll() is None: proc.kill()

def verify(source,filename='integrated.csv'):
    print('Control:',filename)
    digest=checksum(archived(S,T))
    with (source/'service.csv').open(encoding='utf8',newline='') as h:
        samples={x['method']:x for x in csv.DictReader(h)
                 if (x['scope'],x['threshold'],x['round'])==(S,T,'1')}
    with (source/filename).open(encoding='utf8',newline='') as h:
        runs=list(csv.DictReader(h))
    assert [(int(x['round']),x['method']) for x in runs]==[
        (k,m) for k in range(REPEATS+1) for m in PROCEDURES[k%3:]+PROCEDURES[:k%3]]
    for x in runs:
        assert (x['scope'],x['threshold'])==(S,T)
        m=x['method']
        assert x['sha256']==(digest if m=='width' else '')
        for field in ('checks','openings','box_bytes','round_trips','app_bytes','low','high'):
            assert samples[m][field]==x[field]
        assert int(x['integrated_ns'])>=int(x['service_ns'])>0
    med={}
    for m in PROCEDURES:
        z=[int(x['integrated_ns'])/1e6 for x in runs if x['method']==m and int(x['round'])]
        med[m]=median(z)
        print(f'{m}, {len(z)} complete runs, median {median(z):.3f} ms (range {min(z):.3f} to {max(z):.3f}).')
    c=max((med['width']-med[d])/(int(samples[d]['checks'])-int(samples['width']['checks']))
          for d in ('full','early'))
    print(f'Break-even per check from the three integrated medians: {c:.3f} ms.')
    print('PASS. Integrated control, final bounds, counts, communications and witness sets.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    if not a.check_only: run(a.dest)
    verify(a.dest)

