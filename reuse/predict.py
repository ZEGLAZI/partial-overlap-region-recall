"""Generate two comparisons from the public detector stream only.
Independent SORT-style Kalman implementation. No tracker identity metric is used.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import json,sys

def matches(boxes,ref):
    if not len(boxes) or not len(ref):return {}
    x=np.asarray(boxes,dtype=float)[:,None,:];y=np.asarray(ref,dtype=float)[None,:,:]
    area=lambda b:np.prod(b[...,2:]-b[...,:2],axis=-1)
    i=np.prod(np.maximum(0,np.minimum(x[...,2:],y[...,2:])-np.maximum(x[...,:2],y[...,:2])),axis=-1)
    iou=i/(area(x)+area(y)-i)
    u,v=linear_sum_assignment(-iou)
    return {int(i):int(j) for i,j in zip(u,v) if iou[i,j]>=.30}

def measure(box):
    l,t,r,b=box; w=r-l;h=b-t
    return np.array([(l+r)/2,(t+b)/2,w*h,w/h])
def project(x):
    w=np.sqrt(x[2]*x[3]); h=x[2]/w
    return np.array([x[0]-w/2,x[1]-h/2,x[0]+w/2,x[1]+h/2])
F=np.eye(7);F[:3,4:]=np.eye(3)
Q=np.diag([1,1,1,1,.01,.01,.0001])
R=np.diag([1,1,10,10])
class Track:
    def __init__(self,box):
        self.x=np.r_[measure(box),0.,0.,0.]
        self.P=np.diag([10.,10.,10.,10.,10000.,10000.,10000.])
        self.run=self.miss=0
    def predict(self):
        if self.x[2]+self.x[6]<=0:self.x[6]=0
        self.x=F@self.x
        self.P=F@self.P@F.T+Q
        if self.miss:self.run=0
        self.miss+=1
        return project(self.x)
    def observe(self,b):
        gain=np.linalg.solve(self.P[:4,:4]+R,self.P[:4,:]).T
        self.x+=gain@(measure(b)-self.x[:4])
        residual=np.eye(7);residual[:,:4]-=gain
        self.P=residual@self.P@residual.T+gain@R@gain.T
        self.run+=1;self.miss=0

def predict(det,out):
    predictions=[]
    for d in json.loads(det.read_text()):
        tracks=[];prev=[]
        limits=[d['width'],d['height']]*2
        for t,boxes in enumerate(d['boxes'],1):
            pairs=matches(boxes,[s.predict() for s in tracks])
            smooth=matches(boxes,prev)
            filtered=[]; averaged=[]
            for i,b in enumerate(boxes):
                if i in pairs:
                    state=tracks[pairs[i]];state.observe(b)
                else:
                    state=Track(b);tracks.append(state)
                if state.run>=3 or t<=3:
                    v=np.clip(np.floor(project(state.x)+.5).astype(int),0,limits).tolist()
                    if v[2]>v[0] and v[3]>v[1]:filtered.append(v)
                averaged.append([(x+y+1)//2 for x,y in zip(b,prev[smooth[i]])] if i in smooth else b)
            tracks=[s for s in tracks if s.miss<=1];prev=boxes
            if t>1:
                predictions.append(dict(key=d['sequence']+'/'+str(t),A=boxes,B1=filtered,B2=averaged))
    out.write_bytes((json.dumps(predictions,separators=(',',':'))+'\n').encode())
if __name__=='__main__': predict(*map(Path,sys.argv[1:]))
