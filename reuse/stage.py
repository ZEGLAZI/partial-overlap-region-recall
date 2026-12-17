"""Reconstruct the owner export, keeping target coordinates out of the public record."""
from pathlib import Path
import sys, csv, json, configparser, hashlib, argparse
from fractions import Fraction
from urllib.request import urlopen
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'curator'))
from export_mot import area,overlap,normalized,save

def raw_sources(raw, download=False):
    data={}
    for d in json.loads((HERE/'sources.json').read_text()):
        p=raw/d['seq']/d['kind']
        if not p.exists() and download:
            url='https://raw.githubusercontent.com/{repository_full_name}/{ref}/{path}'.format(**d)
            b=urlopen(url,timeout=60).read()
        else: b=p.read_bytes()
        assert hashlib.sha256(b).hexdigest()==d['sha256']
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==d['sha']
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(b)
        data[d['seq'],d['kind']]=b.decode('ascii')
    return data

def export(raw,out,download):
    data=raw_sources(raw,download)
    out.mkdir(parents=True,exist_ok=False)
    frames=[]; truth=[]; det=[]
    for seq in sorted({s for s,k in data}):
        c=configparser.ConfigParser()
        c.read_string(data[seq,'ini'])
        W,H,n=[c['Sequence'].getint(k) for k in ('imWidth','imHeight','seqLength')]
        gt=[[] for _ in range(n+1)]
        scored=[[] for _ in range(n+1)]
        for kind in ('gt','fr'):
            for r in csv.reader(data[seq,kind].splitlines()):
                if not r: continue
                t=int(r[0]); assert 1<=t<=n
                b=normalized(r,W,H)
                if b is None: continue
                if kind=='gt':
                    if Fraction(r[6])>0: gt[t].append(b)
                else: scored[t].append((Fraction(r[6]),b))
        boxes=[[b for _,b in sorted(rr,key=lambda v:-v[0])[:20]] for rr in scored]
        det.append(dict(sequence=seq,width=W,height=H,boxes=boxes[1:]))
        for t in range(2,n+1):
            anchors=boxes[t-1]
            targets=[]
            for g in gt[t]:
                v=[(200*i+u)//(2*u) for i,u in (overlap(g,a) for a in anchors)]
                targets.append(dict(area=area(g),values=v))
                truth.append(g)
            frames.append(dict(sequence=seq,key=seq+'/'+str(t),width=W,height=H,anchors=anchors,targets=targets))
        print(seq,n-1,sum(map(len,gt[2:])))
    save(out/'record.json',frames)
    save(out/'detections.json',det)
    save(out/'private.json',truth)
    print('Frames, targets',len(frames),len(truth))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path);p.add_argument('out',type=Path);p.add_argument('--download',action='store_true')
    a=p.parse_args()
    export(a.raw,a.out,a.download)
