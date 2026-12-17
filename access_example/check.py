"""Verify the seventh-anchor example of Fig. 5 from both existing sets of records."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import struct
import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parent/'experiment'
sys.path.insert(0,str(EXP))
from precision_geometry import solve

def area(g):
    return (g[2]-g[0])*(g[3]-g[1])

def intersection(g,b):
    return max(0,min(g[2],b[2])-max(g[0],b[0]))*max(0,min(g[3],b[3])-max(g[1],b[1]))

def detect(g,boxes):
    return int(any(3*intersection(g,b)>=area(g)+area(b) for b in boxes))

def contribution(c):
    return c//2-c%2

def example():
    frames={a['key']:a for a in json.loads((EXP/'precision_inputs/overlap_0.json').read_text('utf8'))['frames'] if a['group']=='Fan'}
    with (EXP/'results/paired_ranking_witnesses.csv').open(encoding='utf8',newline='') as h:
        records={(x['key'],int(x['component']),int(x['anchors'])):x for x in csv.DictReader(h)}
    g=dict(np.load(EXP/'external/fan_geometry.npz'))
    rgb=json.loads((EXP/'external/fan_rgb_blobs.json').read_text('utf8'))['hashes']
    def fetch(k,j,n):
        row=records[k,j,n]
        return dict(zip(map(int,row['codes'].split()),json.loads(row['witnesses']),strict=True))
    sums={n:[0,0] for n in (6,7)}
    examples=[]
    for k,f in frames.items():
        assert (f['width'],f['height'],f['min_side'])==(1280,1282,13)
        for j,y in enumerate(f['targets']):
            outcome={}
            for n in (6,7):
                z=fetch(k,j,n)
                tested=solve(f['width'],f['height'],f['min_side'],y['area'],f['anchors'][:n],
                             y['values'][:n],f['first'],f['second'],0,(1,2))
                assert z.keys()==tested.keys()
                for code,box in z.items():
                    assert area(box)==y['area']
                    assert [intersection(box,b) for b in f['anchors'][:n]]==y['values'][:n]
                    assert 2*detect(box,f['first'])+detect(box,f['second'])==code
                values=[contribution(c) for c in z]
                bounds=[min(values),max(values)]
                outcome[n]=(z,bounds)
                sums[n]=[a+b for a,b in zip(sums[n],bounds)]
            a,prior=outcome[6]
            b,posterior=outcome[7]
            assert b.keys()<=a.keys()
            if a.keys()==b.keys(): continue
            assert len(a)==2 and len(b)==1 and posterior[0]-prior[0]==1 and prior[1]==posterior[1]
            gone,=a.keys()-b.keys()
            kept,=b
            s,num=k.split('_')
            assert s=='dataset2'
            idx,=np.flatnonzero((g['series']==2)&(g['frame']==int(num)))
            original=[int(x) for x in g['boxes'][g['offsets'][idx]+j]]
            assert area(original)==y['area']
            assert [intersection(original,rect) for rect in f['anchors']]==y['values']
            assert 2*detect(original,f['first'])+detect(original,f['second'])==kept
            ref=f['anchors'][6]
            before,after=intersection(a[gone],ref),intersection(b[kept],ref)
            assert before!=after and after==y['values'][6]
            file=HERE/'photos'/(num+'.png')
            w,h=map(int,g['native_wh'][idx])
            if file.is_file():
                buf=file.read_bytes()
                assert hashlib.sha1(b'blob '+str(len(buf)).encode()+b'\0'+buf).hexdigest()==rgb[s+'/rgb/'+num]
                assert (w,h)==struct.unpack('>II',buf[16:24])
            examples.append(dict(frame=num,component=j,anchor=ref,target_area=y['area'],native=[w,h],
                                 six_box=a[gone],seven_box=b[kept],six_code=gone,seven_code=kept,
                                 six_intersection=before,seven_intersection=after,
                                 six_interval=prior,seven_interval=posterior,original=original))
    assert sum(len(f['targets']) for f in frames.values())==64
    assert sums=={6:[-1,19],7:[2,19]}
    assert [(z['frame'],z['component']) for z in examples]==[('05',0),('27',0),('29',0)]
    assert [(z['six_intersection'],z['seven_intersection']) for z in examples]==[(0,6848),(2397,5500),(0,11956)]
    assert [z['frame'] for z in examples if z['original']==z['seven_box']]==['05']
    assert all(z['original']!=z['six_box'] for z in examples)
    return examples

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions must be enabled.')
    records=example()
    if sys.argv[1:]==['--write']:
        (HERE/'examples.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf8',newline='\n')
    assert records==json.loads((HERE/'examples.json').read_text('utf8'))
    print('PASS. Fig. 5. All 64 targets, prefixes 6 and 7, three changed decision sets, '
          'unaltered upper bound and lower bound from -1 to +2. Rectangles verified. Photographs are checked separately when rendering.')

