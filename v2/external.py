"""Rebuild the three additional MOT15 panels from nine content-checked inputs."""
import argparse
import configparser
import csv
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'curator'))
from export_mot import area,best,normalized,overlap,save


def sources(raw_root, download):
    rows = json.loads((HERE/'external_sources.json').read_text('utf8'))
    by_name = {}
    for spec in rows:
        key = spec['seq'],spec['kind']
        path = raw_root.joinpath(*key)
        if not path.exists() and download:
            url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['ref']}/{spec['path']}"
            with urlopen(url,timeout=60) as stream:
                data = stream.read()
        else:
            data = path.read_bytes()
        blob = hashlib.sha1(b'blob '+str(len(data)).encode('ascii')+b'\0'+data).hexdigest()
        if hashlib.sha256(data).hexdigest() != spec['sha256'] or blob != spec['blob']:
            raise ValueError(f'Unexpected file for {key}')
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        by_name[key] = data.decode('ascii')
    return by_name


def export(raw_root,destination,download):
    if destination.exists():
        raise FileExistsError('Choose a new export directory')
    data = sources(raw_root,download)
    frames, responses, panel = [], [], []
    for sequence in sorted({s for s,k in data}):
        config = configparser.ConfigParser()
        config.read_string(data[sequence,'ini'])
        width,height,n = (config['Sequence'].getint(k) for k in ('imWidth','imHeight','seqLength'))
        sample = {3+j*(n-3)//11 for j in range(12)}
        selected = range(3,n+1)
        det = {i-shift:[] for i in selected for shift in range(3)}
        gt = {i:[] for i in selected}
        for kind,index in (('det',det),('gt',gt)):
            for row in csv.reader(data[sequence,kind].splitlines()):
                if not row or int(row[0]) not in index:
                    continue
                score=Fraction(row[6])
                box=normalized(row,width,height)
                if box is None or (kind=='gt' and score<=0):
                    continue
                index[int(row[0])].append((score if kind=='det' else int(row[1]),box))
        outputs={i:[box for score,box in sorted(entries,key=lambda r:-r[0])[:20]]
                 for i,entries in det.items()}
        for i in selected:
            key = sequence+'/'+str(i)
            a,b,refs = (outputs[i-k] for k in range(3))
            targets = []
            for j,(track,rect) in enumerate(gt[i]):
                values = []
                for ref in refs:
                    intersection,union = overlap(rect,ref)
                    values.append((200*intersection+union)//(2*union))
                targets.append(dict(area=area(rect),values=values))
                responses.append(dict(key=key,j=j,track=track,rect=rect,a=best(rect,a),b=best(rect,b)))
            frames.append(dict(group='MOT15',sequence=sequence,key=key,width=width,height=height,
                               min_side=1,anchors=refs,first=a,second=b,targets=targets))
            panel.append(dict(sequence=sequence,key=key,targets=len(targets),sample=int(i in sample)))
    assert sum(f['sample'] for f in panel)==36 and len({f['key'] for f in frames})==len(frames)
    destination.mkdir(parents=True)
    save(destination/'packet.json',dict(scale=100,frames=frames))
    save(destination/'custodian.json',responses)
    save(destination/'frames.json',panel)
    print(len(frames),'frames;',len(responses),'occurrences.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--download',action='store_true')
    args=p.parse_args()
    export(args.raw,args.dest,args.download)
