"""Measure local annotation access through two persistent processes and binary pipes."""
import argparse
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from geometry_cost import CASES,archived,frames,data,interval
from comparisons import frame_order
from replay import decision,list_order,signed
from export_mot import overlap

HEADER=struct.Struct('<BI')   # operation, number of identifiers
INDEX=struct.Struct('<II')    # frame number, position in frame
PLAN=struct.Struct('<IIbb')   # as above, plus the two endpoints
PAIR=struct.Struct('<ii')     # two hit totals or two bounds
BOX=struct.Struct('<iiii')    # pixel coordinates
STATS=struct.Struct('<IIIII')
FULL,EARLY,QUERY,DELEGATE,DONE,QUIT=range(6)
METHODS=['full','early','uncertain','file','random','width','frame','width16','delegate']
BASE={'full','early'}

def read(stream,size):
    b=stream.read(size)
    if len(b)!=size:
        raise EOFError((size,len(b)))
    return b

def hit(rect,boxes,p,q):
    for box in boxes:
        i,u=overlap(rect,box)
        if q*i>=p*u:
            return 1
    return 0

def stage(root,scope,ff):
    # Only the owner executes this conversion. Stored hit labels are discarded.
    ann={(x['key'],x['j']):x['rect'] for x in data(scope,'custodian.json')}
    paths=[]
    for i,f in enumerate(ff):
        path=root/f'{i}.bin'
        paths.append(path)
        if f['targets']:
            with path.open('xb') as h:
                for j in range(len(f['targets'])):
                    h.write(BOX.pack(*ann[f['key'],j]))
    return paths

class Archive:
    def __init__(self,ff,paths,t):
        self.ff,self.paths=ff,paths
        self.p,self.q=map(int,t.split('/'))
        self.handle=self.current=None
        self.n=self.m=self.b=0
    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.current=self.handle=None
    def change(self,i):
        if self.current!=i:
            self.close()
            self.handle=self.paths[i].open('rb',buffering=0)
            self.m+=1
            self.current=i
    def both(self,i,rect):
        f=self.ff[i]
        return 2*hit(rect,f['first'],self.p,self.q)+hit(rect,f['second'],self.p,self.q)
    def take(self,i,j):
        self.change(i)
        self.handle.seek(j*BOX.size)
        b=read(self.handle,BOX.size)
        self.n+=1
        self.b+=len(b)
        return self.both(i,BOX.unpack(b))
    def complete(self):
        a=b=0
        for i,f in enumerate(self.ff):
            if not f['targets']: continue
            self.change(i)
            blob=self.handle.read()
            self.b+=len(blob)
            self.n+=len(blob)//BOX.size
            for rect in BOX.iter_unpack(blob):
                c=self.both(i,rect)
                a+=c//2
                b+=c%2
        self.close()
        return PAIR.pack(a,b)
    def early(self):
        # No overlap record. Identical lists contribute zero. Empty lists cannot hit.
        lo=hi=0
        rows=[]
        for i,f in enumerate(self.ff):
            if f['first']==f['second']: continue
            a,b=-int(bool(f['second'])),int(bool(f['first']))
            lo+=len(f['targets'])*a
            hi+=len(f['targets'])*b
            rows.extend((i,j,a,b) for j in range(len(f['targets'])))
        return self.prefix(lo,hi,rows)
    def prefix(self,lo,hi,plan):
        for i,j,a,b in plan:
            if decision(lo,hi) is not None: break
            v=signed(self.take(i,j))
            lo+=v-a
            hi+=v-b
        self.close()
        return PAIR.pack(lo,hi)

def owner(scope,t):
    ff=frames(scope)
    reader,writer=sys.stdin.buffer,sys.stdout.buffer
    with tempfile.TemporaryDirectory(prefix='frame_boxes_') as folder:
        paths=stage(Path(folder),scope,ff)
        writer.write(b'+')
        writer.flush()
        store=Archive(ff,paths,t)
        calls=wire=0
        while True:
            op,n=HEADER.unpack(read(reader,HEADER.size))
            if op==QUIT: break
            if op==DONE:
                # A separate instrumentation channel in time. No answers travel here.
                store.close()
                writer.write(STATS.pack(store.n,store.m,store.b,calls,wire))
                writer.flush()
                store=Archive(ff,paths,t)
                calls=wire=0
                continue
            body_size=0
            if op==FULL: answer=store.complete()
            elif op==EARLY: answer=store.early()
            elif op==QUERY:
                body_size=n*INDEX.size
                answer=bytes(store.take(i,j) for i,j in INDEX.iter_unpack(read(reader,body_size)))
            elif op==DELEGATE:
                body_size=PAIR.size+n*PLAN.size
                bounds=PAIR.unpack(read(reader,PAIR.size))
                answer=store.prefix(*bounds,PLAN.iter_unpack(read(reader,n*PLAN.size)))
            else: raise ValueError(op)
            wire+=HEADER.size+body_size+len(answer)
            calls+=1
            writer.write(answer)
            writer.flush()
        store.close()

def measured(proc,scope,t,method,rep,items,allowed,ids):
    calls=wire=0
    def rpc(msg,amount):
        nonlocal calls,wire
        proc.stdin.write(msg)
        proc.stdin.flush()
        reply=read(proc.stdout,amount)
        wire+=len(msg)+len(reply)
        calls+=1
        return reply
    start=time.perf_counter_ns()
    if method in BASE:
        a,b=PAIR.unpack(rpc(HEADER.pack(FULL if method=='full' else EARLY,0),PAIR.size))
        lo,hi=(a-b,a-b) if method=='full' else (a,b)
    else:
        lo=sum(r.low for r in items)
        hi=sum(r.high for r in items)
        if decision(lo,hi) is None or method=='uncertain':
            rule={'width16':'width','delegate':'width','uncertain':'file'}.get(method,method)
            order=(frame_order(items) if rule=='frame' else list_order(items,rule,scope,t,rep))
            if method=='delegate':
                payload=HEADER.pack(DELEGATE,len(order))+PAIR.pack(lo,hi)
                payload+=b''.join(PLAN.pack(ids[r.key],r.j,r.low,r.high) for r in order)
                lo,hi=PAIR.unpack(rpc(payload,PAIR.size))
            else:
                size={'uncertain':max(1,len(order)),'width16':16}.get(method,1)
                for k in range(0,len(order),size):
                    group=order[k:k+size]
                    payload=HEADER.pack(QUERY,len(group))
                    payload+=b''.join(INDEX.pack(ids[r.key],r.j) for r in group)
                    for r,c in zip(group,rpc(payload,len(group)),strict=True):
                        if c not in allowed[r.identity]: raise ValueError('Inconsistent decision')
                        v=signed(c)
                        lo+=v-r.low
                        hi+=v-r.high
                    if decision(lo,hi) is not None: break
    assert decision(lo,hi) is not None
    wall=time.perf_counter_ns()-start
    proc.stdin.write(HEADER.pack(DONE,0))
    proc.stdin.flush()
    n,m,b,count,traffic=STATS.unpack(read(proc.stdout,STATS.size))
    assert (b,count,traffic)==(16*n,calls,wire)
    return n,m,b,calls,wire,lo,hi,wall

def run(dest,reps,random_reps,cases=CASES):
    dest.mkdir(exist_ok=True,parents=True)
    metadata=dict(measured_rounds=reps,discarded_rounds=1,random_mot17_half=random_reps,
                  methods=METHODS,cases=cases,clock='perf_counter_ns',
                  python=sys.version.split()[0],platform=sys.platform)
    with (dest/'service.json').open('x',encoding='utf8') as j:
        j.write(json.dumps(metadata,indent=2)+'\n')
    with (dest/'service.csv').open('x',encoding='utf8',newline='') as h:
        w=csv.writer(h,lineterminator='\n')
        w.writerow(['scope','threshold','method','round','checks','openings','box_bytes',
                    'round_trips','app_bytes','low','high','elapsed_ns'])
        for scope,t in cases:
            ff=frames(scope)
            ids={f['key']:i for i,f in enumerate(ff)}
            rows=archived(scope,t)
            items=[interval(*r) for r in rows]
            allowed={(k,j):set(z) for k,j,z in rows}
            assert [r.identity for r in items]==[(f['key'],j) for f in ff for j in range(len(f['targets']))]
            cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--owner',scope,t]
            start=time.perf_counter()
            with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
                try:
                    assert read(proc.stdout,1)==b'+'
                    last=random_reps if (scope,t)==CASES[0] else reps
                    for k in range(max(reps,last)+1):
                        z=k%len(METHODS)
                        methods=METHODS[z:]+METHODS[:z] if k<=reps else ['random']
                        for method in methods:
                            result=measured(proc,scope,t,method,k-1,items,allowed,ids)
                            w.writerow([scope,t,method,k,*result])
                        if k%50==0: h.flush()
                    proc.stdin.write(HEADER.pack(QUIT,0))
                    proc.stdin.flush()
                    assert proc.wait(timeout=45)==0
                finally:
                    if proc.poll() is None: proc.kill()
            h.flush()
            print(scope,t,'complete',round(time.perf_counter()-start,1),'s',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',nargs='?',type=Path)
    p.add_argument('--owner',nargs=2)
    p.add_argument('--reps',type=int,default=18)
    p.add_argument('--random',type=int,default=1000)
    p.add_argument('--first-only',action='store_true')
    a=p.parse_args()
    if a.owner: owner(*a.owner)
    elif a.dest: run(a.dest,a.reps,a.random,CASES[:1] if a.first_only else CASES)
    else: p.error('supply the destination directory')

