"""Time a fresh single-process two-list run and verify every returned witness file."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACKETS = [
    ('Mixed-exact','experiment/precision_inputs/overlap_0.json','experiment/results/witnesses_0.json'),
    ('Mixed-hundredth','experiment/precision_inputs/overlap_100.json','experiment/results/witnesses_100.json'),
    ('Mixed-tenth','experiment/precision_inputs/overlap_10.json','experiment/results/witnesses_10.json'),
    ('MOT17-hundredth','curator/inputs/packet.json','curator/inputs/witnesses.json'),
    ('TUD-hundredth','curator/transfer/packet.json','curator/transfer/witnesses.json')]

def peak_mib():
    if sys.platform == 'win32':
        import ctypes as c
        from ctypes import wintypes as w
        class Counters(c.Structure):
            _fields_ = [('cb',w.DWORD),('page_faults',w.DWORD)] + [(n,c.c_size_t) for n in
                ('peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
        counters = Counters(); counters.cb = c.sizeof(counters)
        kernel = c.windll.kernel32; kernel.GetCurrentProcess.restype = w.HANDLE
        memory_info=c.windll.psapi.GetProcessMemoryInfo
        memory_info.argtypes=[w.HANDLE,c.POINTER(Counters),w.DWORD]
        memory_info.restype=w.BOOL
        if not memory_info(kernel.GetCurrentProcess(),c.byref(counters),counters.cb):
            raise OSError('Could not measure peak working set')
        return counters.peak_ws/2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak/(2**20 if sys.platform == 'darwin' else 1024)

def child(packet,output):
    sys.path.insert(0,str(ROOT/'experiment'))
    from precision_evaluate import evaluate
    evaluate(packet,output,workers=1)
    print(json.dumps({'peak_mib':peak_mib()}),flush=True)

def run(dest,reps,mot15=False):
    import numpy as np
    if dest.exists():
        raise FileExistsError('Use a new measurements directory')
    dest.mkdir(parents=True)
    cpu = platform.processor()
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    (dest/'environment.json').write_text(json.dumps(dict(system=platform.platform(),cpu=cpu,
        logical_cpus=os.cpu_count(),python=platform.python_version(),numpy=np.__version__,workers=1,
        repetitions=reps,prefatory_rounds=1),indent=2),encoding='utf8')
    selections = [('MOT15-hundredth','v2/mot15_full/packet.json','v2/mot15_full/witnesses.json')] if mot15 else PACKETS
    expected={n:json.loads((ROOT/ref).read_text('utf8')) for n,p,ref in selections}
    with tempfile.TemporaryDirectory() as temp,(dest/'runs.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f);writer.writerow(('round','case','wall_seconds','peak_mib','target_threshold_pairs','output_sha256'))
        for rep in range(reps+1):
            rotation=rep%len(selections)
            for n,p,ref in selections[rotation:]+selections[:rotation]:
                output=Path(temp)/'witnesses.json'
                t=time.perf_counter()
                proc=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--child',str(ROOT/p),str(output)],
                                    capture_output=True,text=True,env=env)
                if proc.returncode:
                    raise RuntimeError(proc.stderr[-2000:])
                elapsed=time.perf_counter()-t
                stat=json.loads(proc.stdout.strip().splitlines()[-1])
                data=output.read_bytes(); rows=json.loads(data)
                if rows!=expected[n]:
                    raise ValueError(f'Witness mismatch for {n}')
                writer.writerow((rep,n,round(elapsed,6),round(stat['peak_mib'],3),len(rows),hashlib.sha256(data).hexdigest()))
                f.flush();print(rep,n,round(elapsed,3),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child',nargs=2,type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--repetitions',type=int,default=5)
    parser.add_argument('--mot15',action='store_true',help='Use the three additional complete series')
    args=parser.parse_args()
    if args.child:
        child(*args.child)
    elif args.out is not None and args.repetitions>0:
        run(args.out,args.repetitions,args.mot15)
    else:
        parser.error('Provide --out and a positive number of repetitions.')
