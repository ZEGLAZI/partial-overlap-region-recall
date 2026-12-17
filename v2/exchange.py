"""Replay a local request/response interface without sending target coordinates."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from comparisons import HERE, ROOT, frame_order, load
from replay import THRESHOLDS, decision, list_order, public_rows, signed, write_csv
from export_mot import overlap

def respond(src):
    targets={(r['key'],r['j']):r['rect'] for r in load(src/'custodian.json')}
    frames={f['key']:f for f in load(src/'packet.json')['frames']}
    for row in sys.stdin:
        key,j,threshold=json.loads(row)
        p,q=map(int,threshold.split('/'))
        if threshold not in THRESHOLDS:
            raise ValueError('Unsupported threshold')
        target=targets[(key,j)]
        def reached(boxes):
            return any(q*i>=p*u for i,u in (overlap(b,target) for b in boxes))
        value=2*reached(frames[key]['first'])+reached(frames[key]['second'])
        print(value,flush=True)

def run(server,scope,threshold,kind,items,possible):
    lo=sum(t.low for t in items)
    hi=sum(t.high for t in items)
    order=frame_order(items) if kind=='frame' else list_order(items,kind,scope,threshold)
    sent=loads=0
    last=None
    digest=hashlib.sha256()
    for t in order:
        if decision(lo,hi) is not None:
            break
        msg=json.dumps([t.key,t.j,threshold],separators=(',',':'))
        server.stdin.write(msg+'\n');server.stdin.flush()
        answer=server.stdout.readline().strip()
        if answer not in ('0','1','2','3') or int(answer) not in possible[t.identity]:
            raise ValueError(f'Inconsistent reply for {t.identity}')
        value=signed(int(answer))
        lo+=value-t.low;hi+=value-t.high
        digest.update((msg+' '+answer+'\n').encode())
        sent+=1;loads+=int(last!=t.key);last=t.key
    assert decision(lo,hi) is not None
    return dict(scope=scope,threshold=threshold,policy=kind,checks=sent,openings=loads,
                final_low=lo,final_high=hi,transcript_sha256=digest.hexdigest())

def exchange(destination):
    results=[]
    sources=[('MOT17',ROOT/'curator/inputs'),('TUD',ROOT/'curator/transfer'),('MOT15',HERE/'mot15_full')]
    for group,folder in sources:
        args=[sys.executable,'-B',str(Path(__file__).resolve()),'--respond',str(folder)]
        with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as server:
            try:
                # This process uses public witness sets. Only the server opens the original boxes.
                for t in THRESHOLDS:
                    items,possible=public_rows(folder/'witnesses.json',t)
                    names=['Pooled-MOT17'] if group=='MOT17' else sorted({r.key.split('/')[0] for r in items})
                    for name in names:
                        panel=items if group=='MOT17' else [r for r in items if r.key.startswith(name+'/')]
                        for kind in ('width','file','frame'):
                            results.append(run(server,name,t,kind,panel,possible))
            finally:
                server.stdin.close()
            if server.wait()!=0:
                raise RuntimeError('The custodian process failed.')
    # Check against the ordinary archived replay only after every session has terminated.
    with (HERE/'results/policies.csv').open(encoding='ascii',newline='') as f:
        expected={(r['scope'],r['threshold'],r['policy']):r for r in csv.DictReader(f)}
    for r in results:
        baseline=expected[r['scope'],r['threshold'],r['policy']]
        assert all(r[k]==int(baseline[k]) for k in ('checks','openings','final_low','final_high'))
    assert len(results)==36
    write_csv(destination,results)
    print(len(results),'sessions and',sum(r['checks'] for r in results),'individual replies verified.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',nargs='?',type=Path)
    parser.add_argument('--respond',type=Path)
    args=parser.parse_args()
    if args.respond:
        respond(args.respond)
    elif args.destination:
        exchange(args.destination)
    else:
        parser.error('Provide the output CSV path.')
