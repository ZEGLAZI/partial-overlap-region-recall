"""Exhaustive forward evaluation and deterministic layouts for the solver controls."""
import json
from math import ceil
from pathlib import Path
import random
import sys

import numpy as np
from block_check import measurement, pixels, validate

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experiment'))
from precision_geometry import solve

def build(width,height,minimum,refs,a,b,rect,scale,t):
    frame=dict(width=width,height=height,min_side=minimum,anchors=refs,first=a,second=b)
    target=dict(area=pixels(rect),values=[measurement(f,rect,scale) for f in refs])
    return frame,target,scale,t

def shapes(f,t):
    s=t['area']
    return [(w,s//w) for w in range(f['min_side'],f['width']+1)
            if not s%w and f['min_side']<=s//w<=f['height']]

def sweep(f,t,scale,threshold):
    return solve(f['width'],f['height'],f['min_side'],t['area'],
                 f['anchors'],t['values'],f['first'],f['second'],scale,threshold)

def exhaustive(f,t,scale,threshold):
    """Compare every origin of every shape with the recorded values in the forward direction."""
    p,q=threshold
    hits={}
    for w,h in shapes(f,t):
        x=np.arange(f['width']-w+1)[None,:]
        y=np.arange(f['height']-h+1)[:,None]
        domain=(len(y),x.size)
        def counts(box):
            u=np.maximum(0,np.minimum(x+w,box[2])-np.maximum(x,box[0]))
            v=np.maximum(0,np.minimum(y+h,box[3])-np.maximum(y,box[1]))
            i=u*v
            return i,t['area']+pixels(box)-i
        allowed=np.ones(domain,dtype=bool)
        for box,z in zip(f['anchors'],t['values'],strict=True):
            i,union=counts(box)
            record=(2*scale*i+union)//(2*union) if scale else i
            allowed &= (record==z)
        if not allowed.any():
            continue
        codes=np.zeros(domain,dtype=int)
        for kind,weight in [('first',2),('second',1)]:
            eligible=np.zeros(domain,dtype=bool)
            for box in f[kind]:
                i,union=counts(box)
                eligible |= q*i>=p*union
            codes+=weight*eligible
        for pair in range(4):
            origins=np.flatnonzero(allowed & (codes==pair))
            if pair not in hits and origins.size:
                v,u=divmod(int(origins[0]),x.size)
                hits[pair]=[u,v,u+w,v+h]
    return hits

def milp_examples():
    for W,H in ((18,13),(36,24),(72,48)):
        x,y=W//3-1,H//3
        rect=[x,y,x+5,y+4]
        a=[rect,[x-4,y,x+1,y+4]]
        b=[[x+2,y,x+7,y+4],[x+4,y-2,x+8,y+3]]
        layouts=[[[0,0,W-1,H],[0,0,3,2]],[[x+1,y-2,x+4,y+5],[x-2,y+2,x+4,y+6]]]
        for k,refs in enumerate(layouts):
            for d in (0,100,10):
                for p,q in ((1,2),(7,10)):
                    label=f'{W}x{H}-{k}-{d}-{p}of{q}'
                    yield label,build(W,H,1,refs,a,b,rect,d,(p,q))

def small_check():
    rng=random.Random(92173)
    infeasible=0
    for k in range(1500):
        d=(0,10,100)[k%3]
        w,h=rng.randint(3,8),rng.randint(2,7)
        def box():
            l,r=sorted(rng.sample(range(w+1),2))
            a,b=sorted(rng.sample(range(h+1),2))
            return [l,a,r,b]
        g=box()
        side=rng.randint(1,min(g[2]-g[0],g[3]-g[1]))
        refs=[box() for _ in range(rng.randrange(5))]
        aa=[box() for _ in range(rng.randrange(4))]
        bb=aa if k%11==0 else [box() for _ in range(rng.randrange(4))]
        t=rng.choice(((1,2),(7,10),(1,3),(1,1)))
        if k%20==0:
            refs.extend([g,g])
        case=build(w,h,side,refs,aa,bb,g,d,t)
        if k%20==0:
            case[1]['values'][-1]=0
        direct=exhaustive(*case)
        try:
            found=sweep(*case)
        except ValueError as exc:
            if 'No compatible rectangle' not in str(exc):
                raise
            found={}
        assert direct.keys()==found.keys()
        validate(*case,found)
        infeasible+=not direct
    assert infeasible==75
    print('1,500 small records matched exhaustive evaluation, including 75 inconsistent records.')

def check_milp_archive():
    bank=json.loads((HERE/'milp_witnesses.json').read_text('utf8'))
    n=m=0
    for key,case in milp_examples():
        base=exhaustive(*case)
        fast=sweep(*case)
        saved={int(k):v for k,v in bank.pop(key).items()}
        assert base.keys()==fast.keys()==saved.keys()
        for out in (base,fast,saved):
            validate(*case,out)
        n+=1; m+=len(saved)
    assert not bank and n==36
    print(n,'MILP decision sets and',m,'stored MILP witnesses verified by direct enumeration and the sweep.')

if __name__=='__main__':
    small_check()
    check_milp_archive()
