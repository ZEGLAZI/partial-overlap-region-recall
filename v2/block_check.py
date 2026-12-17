"""Verify independent native-grid decision sets and one rectangle per attained pair."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from measure_solver import PACKETS
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'verification'))
from verify_records import decision,line,measurement,pixels

def validate(f,t,scale,threshold,witness):
    p,q=threshold
    for k,b in witness.items():
        assert 0<=b[0]<b[2]<=f['width'] and 0<=b[1]<b[3]<=f['height']
        assert min(b[2]-b[0],b[3]-b[1])>=f['min_side'] and pixels(b)==t['area']
        assert [measurement(ref,b,scale) for ref in f['anchors']]==t['values']
        assert 2*decision(b,f['first'],p,q)+decision(b,f['second'],p,q)==int(k)

def inputs(packet,records):
    index={(r['group'],r['key'],r['j'],r['threshold']):r['witnesses'] for r in records}
    for f in packet['frames']:
        for j,t in enumerate(f['targets']):
            for p,q in ((1,2),(7,10)):
                yield f,t,packet['scale'],(p,q),index.pop((f['group'],f['key'],j,f'{p}/{q}'))
    assert not index

def verify(engine,out,runtime=None):
    sets=0
    signatures=[]
    all_packets=PACKETS+[('MOT15-hundredth','v2/mot15_full/packet.json','v2/mot15_full/witnesses.json')]
    with tempfile.TemporaryDirectory() as d:
        source,result=Path(d)/'input.dat',Path(d)/'solution.dat'
        for name,path,ref in all_packets:
            packet=json.loads((ROOT/path).read_text('utf8'))
            expected=json.loads((ROOT/ref).read_text('utf8'))
            instances=list(inputs(packet,expected))
            with source.open('w',encoding='ascii') as f:
                for frame,t,scale,(p,q),_ in instances:
                    f.write(line(frame,t,scale,p,q,False)+'\n')
            command = ([] if runtime is None else [runtime]) + [str(engine.resolve()),str(source),str(result),'--witnesses']
            subprocess.run(command,check=True)
            responses=result.read_text('ascii').splitlines()
            instances_checked=certificates=different=0
            for info,answer in zip(instances,responses,strict=True):
                frame,target,scale,threshold,expected_pairs=info
                fields=list(map(int,answer.split()))
                mask,count=fields[:2]
                found={str(fields[i]):fields[i+1:i+5] for i in range(2,len(fields),5)}
                assert count==0 and set(found)==set(expected_pairs)
                assert mask==sum(1<<int(i) for i in found)
                validate(frame,target,scale,threshold,found)
                validate(frame,target,scale,threshold,expected_pairs)
                instances_checked+=1; certificates+=len(found)
                different+=sum(found[k]!=expected_pairs[k] for k in found)
            sig=hashlib.sha256(('\n'.join(responses)+'\n').encode()).hexdigest()
            signatures.append((name,instances_checked,certificates,different,sig))
            sets+=instances_checked
            print(name, instances_checked, certificates, 'checked', flush=True)
    with out.open('w',encoding='ascii',newline='') as f:
        w=csv.writer(f);w.writerow(('case','sets','witnesses_per_engine','different_rectangles','lf_output_sha256'))
        w.writerows(signatures)
    print(sets,'identical decision sets, both sets of witnesses forward checked.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('engine',type=Path)
    p.add_argument('csv',type=Path)
    p.add_argument('--runtime')
    args=p.parse_args()
    verify(args.engine,args.csv,args.runtime)
