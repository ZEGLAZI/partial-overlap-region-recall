"""Generate a new third list from the archived public packets. Then replay old answers."""
import sys,json,csv
from pathlib import Path
from predict import matches
from reply import replies
from history import verify,summary
from results import write,pairs
HERE=Path(__file__).resolve().parent
folders={'later':'curator/inputs','tud':'curator/transfer','delay':'v2/mot15_full'}
def read(path):return json.loads(path.read_text())
def save(path,data):path.write_bytes((json.dumps(data,separators=(',',':'))+'\n').encode())
def export(d):
    d.mkdir(exist_ok=True,parents=True)
    records=[];queries=[]
    for name,p in folders.items():
        src=read(HERE.parent/p/'packet.json');assert src['scale']==100
        for f in src['frames']:
            assert f['min_side']==1
            r={k:f[k] for k in ('key','sequence','width','height','anchors','targets')}
            if name=='later':r['sequence']='MOT17 second'
            records.append(r)
            A,B=f['first'],f['second'];idx=matches(A,B)
            C=[[(u+v+1)//2 for u,v in zip(a,B[idx[i]])] if i in idx else a for i,a in enumerate(A)]
            queries.append(dict(key=f['key'],A=A,B1=B,B2=C))
    save(d/'record.json',records);save(d/'queries.json',queries)
def answer(d):
    saved={};gt={}
    for name,p in folders.items():
        for r in read(HERE.parent/p/'custodian.json'):
            gt[r['key'],r['j']]=r['rect']
        for r in read(HERE.parent/'average'/'witnesses'/(name+'.json')):
            saved[r['key'],r['j']]={(a,b) for a,b,*_ in r['states']}
    truth=[]
    with (d/'states').open() as st:
        for f in read(d/'record.json'):
            for j in range(len(f['targets'])):
                key=f['key'],j;truth.append(gt.pop(key))
                assert {(a,b) for a,b,*_ in pairs(next(st))}==saved.pop(key)
                next(st)
        assert not st.read() and not gt and not saved
    save(d/'private.json',truth)
    with (d/'replies.dat').open('w',newline='\n') as h:
        for row in replies(d):print(*row,file=h)
    result=[x for x in summary(verify(d),archive=True) if x['earlier']==1 and x['stage']=='checked']
    with (HERE.parent/'average/results/checks.csv').open() as fp:
        prev={r['population']:int(r['checks']) for r in csv.DictReader(fp)
              if r['order']=='width' and r['method']=='common'}
    assert len(result)==6 and all(prev[x['sequence']]==x['retained'] for x in result)
    write(result,d/'archive.csv')
if __name__=='__main__':
    {'export':export,'answer':answer}[sys.argv[1]](Path(sys.argv[2]))
