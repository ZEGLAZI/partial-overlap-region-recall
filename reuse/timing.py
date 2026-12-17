"""Local sequential use, measured separately from file preparation.
A validated C++17 triple binary must be supplied. No injected delays.
"""
import json,csv,subprocess,sys,time,platform,statistics
from pathlib import Path
from service import load,direct,assess
from results import write
HERE=Path(__file__).resolve().parent
def run(d,exe,dest):
    owner,byseq=load(d)
    gt=direct(owner,byseq)
    def comparison():
        with (d/'in.dat').open('rb') as f,(d/'benchmark.tmp').open('wb') as out:
            subprocess.run([exe],stdin=f,stdout=out,check=True)
        subprocess.run([sys.executable,'-B',HERE/'plan.py',d/'benchmark.tmp',d/'log.json','joint',d/'ordered.tmp'],check=True)
        p=json.loads((d/'ordered.tmp').read_text())
        return assess(p,owner)
    def scan():return direct(owner,byseq)
    obs=[]
    for r in range(10):
        for command in ((scan,comparison) if r%2==0 else (comparison,scan)):
            t=time.perf_counter_ns()
            v=command()
            ns=time.perf_counter_ns()-t
            if command==scan:
                assert v==gt;calls=sum(map(len,byseq.values()))
            else:
                calls=sum(z[0] for z in v.values())
                assert all(L<=gt[s]<=U for s,(n,L,U) in v.items())
            if r:obs.append(dict(round=r,method=command.__name__,ns=ns,calls=calls))
    write(obs,dest)
    for m in ['scan','comparison']:
        times=[r['ns']/1e6 for r in obs if r['method']==m]
        print(m,min(times),statistics.median(times),max(times))
    for f in ['benchmark.tmp','ordered.tmp']: (d/f).unlink()
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]).resolve(),Path(sys.argv[3]))
