"""Original E53 mathematics, extracted by AST; no original notebook side effects.
IO adapters (set_repo/download) are assigned by the worker. Feature/geometry
function bodies remain verbatim. Source attribution: user's E53_MULTI(1).ipynb.
"""
import json, hashlib
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import median_filter
SEED=270930
WIDTH=1280
NMS_THR=.30
SPECS=[(72,48,36,24),(112,64,56,32),(160,80,80,40)]
E52_MAX_CANDS=60
E52_MASK_SIDE=64
E52_RANDOM_SEEDS=(5001,5002,5003)
E52_PROMPTS=("P_GEOM","P_CENTER","P_RANDOM_A","P_RANDOM_B","P_RANDOM_C")
CAL={}
REPOS={}
def seq_name(seq):
    return seq.rstrip("/").split("/")[-1]

def stem_ts(path):
    return Path(path).stem.split("_")[-1]

def round_robin_cap(by_seq,target):
    seqs=sorted(by_seq)
    out=[]
    level=0
    while len(out)<target:
        added=False
        for s in seqs:
            if level<len(by_seq[s]):
                out.append(by_seq[s][level])
                added=True
                if len(out)>=target:
                    break
        if not added:
            break
        level+=1
    return out

def matrix_pose(p):
    q=np.asarray(p,dtype=float)
    w,x,y,z=q[3:]
    qn=w*w+x*x+y*y+z*z
    if qn<1e-12:
        raise ValueError("bad quaternion")
    w,x,y,z=np.array([w,x,y,z])/np.sqrt(qn)
    R=np.array([
        [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],
    ])
    T=np.eye(4)
    T[:3,:3]=R
    T[:3,3]=q[:3]
    return T

def calibration(seq):
    global CAL
    if seq in CAL:
        return CAL[seq]

    j=json.loads(download(seq+"/export/output.laz.trajectory.json").read_text())
    ci=j["camera_infos"]
    ext=j["sensor_to_trajectory_poses"]
    a,b=ci["cam_1"],ci["cam_0"]

    rawW=int(a["image_width"])
    rawH=int(a["image_height"])
    scale=min(1,WIDTH/rawW)
    W=int(round(rawW*scale))
    H=int(round(rawH*scale))

    def K(c):
        return np.array([
            [c["fx"]*scale,0,c["cx"]*scale],
            [0,c["fy"]*scale,c["cy"]*scale],
            [0,0,1],
        ],float)

    K1,K0=K(a),K(b)
    D1=np.asarray(a["dist_coeffs"],float)
    D0=np.asarray(b["dist_coeffs"],float)

    T10=np.linalg.inv(matrix_pose(ext["cam_0"])) @ matrix_pose(ext["cam_1"])
    R,t=T10[:3,:3],T10[:3,3].reshape(3,1)

    R1,R0,P1,P0,Q,roi1,roi0=cv2.stereoRectify(
        K1,D1,K0,D0,(W,H),R,t,
        flags=cv2.CALIB_ZERO_DISPARITY,alpha=0
    )
    m1=cv2.initUndistortRectifyMap(K1,D1,R1,P1,(W,H),cv2.CV_32FC1)
    m0=cv2.initUndistortRectifyMap(K0,D0,R0,P0,(W,H),cv2.CV_32FC1)

    fb=float(P1[0,0]*np.linalg.norm(t))
    CAL[seq]=(W,H,R1,P1,fb,m1,m0,K1,D1)
    return CAL[seq]

def nominal_depth(L,R,fb):
    disp=cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=192,
        blockSize=5,
        P1=8*5*5,
        P2=32*5*5,
        disp12MaxDiff=1,
        uniquenessRatio=8,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    ).compute(L,R)/16.0

    z=np.full(disp.shape,np.nan,np.float32)
    good=disp>1
    z[good]=fb/disp[good]
    z[(z<=1)|(z>=45)]=np.nan
    return z

def depth_to_xyz(z,P):
    H,W=z.shape
    ys,xs=np.indices((H,W),dtype=np.float32)
    return np.stack([
        (xs-P[0,2])*z/P[0,0],
        (ys-P[1,2])*z/P[1,1],
        z
    ],axis=-1)

def global_plane(z,P,rr):
    H,W=z.shape
    yy=np.indices((H,W))[0]
    mask=np.isfinite(z)&(z>1)&(z<45)&(yy>int(.49*H))
    ys,xs=np.where(mask)
    if len(xs)<1500:
        return None

    ii=rr.choice(len(xs),min(12000,len(xs)),replace=False)
    zz=z[ys[ii],xs[ii]]
    pts=np.stack([
        (xs[ii]-P[0,2])*zz/P[0,0],
        (ys[ii]-P[1,2])*zz/P[1,1],
        zz
    ],axis=1)

    best=None
    bestn=0
    for _ in range(120):
        a=pts[rr.choice(len(pts),3,replace=False)]
        n=np.cross(a[1]-a[0],a[2]-a[0])
        nn=np.linalg.norm(n)
        if nn<1e-8:
            continue
        n/=nn
        if abs(n[1])<.55:
            continue
        d=-a[0]@n
        ind=np.abs(pts@n+d)<.07
        if int(ind.sum())>bestn:
            best=(n,d,ind)
            bestn=int(ind.sum())

    if best is None or bestn<min(700,len(pts)*.25):
        return None

    n,d,ind=best
    q=pts[ind]
    c=q.mean(0)
    _,_,vt=np.linalg.svd(q-c,full_matrices=False)
    n=vt[-1]
    d=-c@n

    if abs(n[1])<.55:
        return None
    if n[1]<0:
        n=-n
        d=-d
    return n,float(d),bestn/len(pts)

def proposal_rects(H,W):
    for ww,hh,sx,sy in SPECS:
        for cy in range(int(.54*H)+hh//2,H-hh//2,sy):
            for cx in range(ww//2,W-ww//2,sx):
                yield (
                    int(cx-ww//2),int(cy-hh//2),
                    int(cx+ww//2),int(cy+hh//2)
                )

def wheel_upper(p,radius=.20,step=.10):
    p=np.asarray(p,float)
    out=np.full(len(p),-np.inf)
    for sh in range(-int(radius/step),int(radius/step)+1):
        sag=np.sqrt(max(0.,radius*radius-(sh*step)**2))-radius
        v=np.full(len(p),-np.inf)
        if sh<0:
            v[-sh:]=p[:sh]+sag
        elif sh>0:
            v[:-sh]=p[sh:]+sag
        else:
            v=p+sag
        out=np.maximum(out,v)
    return out

def global_base_score(hmap,z,valid,road,rect):
    x1,y1,x2,y2=rect
    cov=float(road[y1:y2,x1:x2].mean())
    if cov<.28:
        return None

    vals=[]
    for xf in (.25,.50,.75):
        w=x2-x1
        cx=int(round(x1+xf*w))
        span=max(3,min(12,w//8))
        xa=max(x1,cx-span)
        xb=min(x2,cx+span+1)

        yy,xx=np.where(valid[y1:y2,xa:xb])
        yy+=y1
        xx+=xa
        if len(xx)<90:
            continue

        hh=hmap[yy,xx]
        zz=z[yy,xx]
        keep=np.isfinite(hh)&np.isfinite(zz)&(np.abs(hh)<1.2)
        hh=hh[keep]
        zz=zz[keep]
        if len(hh)<80 or np.ptp(zz)<.7:
            continue

        step=.10
        lo=np.floor(np.quantile(zz,.02)/step)*step
        hi=np.ceil(np.quantile(zz,.98)/step)*step
        grid=np.arange(lo,hi+step*.5,step)
        if len(grid)<9 or len(grid)>250:
            continue

        ix=np.rint((zz-lo)/step).astype(int)
        prof=np.full(len(grid),np.nan)
        for j in np.unique(ix):
            q=ix==j
            if 0<=j<len(grid) and q.sum()>=3:
                prof[j]=np.median(hh[q])

        vb=np.isfinite(prof)
        if vb.sum()<max(7,len(grid)*.45):
            continue

        xp=np.flatnonzero(vb)
        prof=np.interp(np.arange(len(grid)),xp,prof[xp])
        prof=median_filter(prof,3,mode="nearest")
        raw=prof-np.median(prof)

        up=wheel_upper(raw)
        dn=-wheel_upper(-raw)
        up-=np.median(up)
        dn-=np.median(dn)

        a1=float(np.quantile(up,.90)-np.quantile(up,.50))
        a2=float(np.quantile(dn,.50)-np.quantile(dn,.10))
        dual=max(a1,a2,0.)
        amp=float(np.quantile(raw,.90)-np.quantile(raw,.10))
        rough=float(np.median(np.abs(np.diff(raw,n=2)))) if len(raw)>2 else 0.
        aa=np.abs(raw)
        prom=max(0.,float(np.quantile(aa,.90)-np.quantile(aa,.50)))

        s=(
            .72*np.tanh(dual/.020)
            +.18*np.tanh(prom/.015)
            +.10*np.tanh(amp/.030)
        )/(1+rough/.010)
        vals.append(float(s*np.sqrt(vb.mean())))

    if not vals:
        return None
    vals=sorted(vals,reverse=True)
    best=vals[0]
    second=vals[1] if len(vals)>1 else 0.
    return float(
        best*(.82+.18*second/max(best,1e-8))*(.85+.15*np.sqrt(cov))
    )

def robust_fit_plane(A,y,iters=3):
    try:
        beta=np.linalg.lstsq(A,y,rcond=None)[0]
    except Exception:
        return None,None

    for _ in range(iters):
        r=y-A@beta
        med=np.median(r)
        sigma=max(1e-4,1.4826*np.median(np.abs(r-med)))
        c=1.5*sigma
        ar=np.abs(r-med)
        w=np.ones(len(y),float)
        bad=ar>c
        w[bad]=c/np.maximum(ar[bad],1e-9)
        sw=np.sqrt(w)
        try:
            beta=np.linalg.lstsq(A*sw[:,None],y*sw,rcond=None)[0]
        except Exception:
            return None,None

    r=y-A@beta
    med=np.median(r)
    sigma=max(.003,1.4826*np.median(np.abs(r-med)))
    return beta,float(sigma)

def local_plane_locked(xyz,hmap,road,rect):
    H,W=road.shape
    x1,y1,x2,y2=rect
    ww=x2-x1
    hh=y2-y1

    padx=int(round(.55*ww))
    pady=int(round(.55*hh))
    ox1=max(0,x1-padx)
    oy1=max(int(.49*H),y1-pady)
    ox2=min(W,x2+padx)
    oy2=min(H,y2+pady)

    if ox2-ox1<ww+10 or oy2-oy1<hh+10:
        return None

    ring=road[oy1:oy2,ox1:ox2].copy()
    gx1=max(ox1,x1-int(.08*ww))
    gx2=min(ox2,x2+int(.08*ww))
    gy1=max(oy1,y1-int(.08*hh))
    gy2=min(oy2,y2+int(.08*hh))
    ring[gy1-oy1:gy2-oy1,gx1-ox1:gx2-ox1]=False

    ry,rx=np.where(ring)
    ry+=oy1
    rx+=ox1
    if len(rx)<180:
        return None

    if len(rx)>900:
        stride=int(np.ceil(len(rx)/900))
        rx=rx[::stride]
        ry=ry[::stride]

    pr=xyz[ry,rx]
    yr=hmap[ry,rx]
    good=np.isfinite(pr).all(1)&np.isfinite(yr)
    pr=pr[good]
    yr=yr[good]
    if len(yr)<150:
        return None

    X=pr[:,0]
    Z=pr[:,2]
    x0=float(np.median(X))
    z0=float(np.median(Z))
    sx=max(.25,float(np.quantile(np.abs(X-x0),.80)))
    sz=max(.50,float(np.quantile(np.abs(Z-z0),.80)))

    xn=(X-x0)/sx
    zn=(Z-z0)/sz
    A=np.stack([np.ones(len(xn)),xn,zn],axis=1)
    beta,sigma=robust_fit_plane(A,yr)
    if beta is None:
        return None

    cm=road[y1:y2,x1:x2]
    cy,cx=np.where(cm)
    cy+=y1
    cx+=x1
    if len(cx)<80:
        return None

    if len(cx)>1200:
        stride=int(np.ceil(len(cx)/1200))
        cx=cx[::stride]
        cy=cy[::stride]

    pc=xyz[cy,cx]
    hc=hmap[cy,cx]
    good=np.isfinite(pc).all(1)&np.isfinite(hc)
    pc=pc[good]
    hc=hc[good]
    if len(hc)<60:
        return None

    xn=(pc[:,0]-x0)/sx
    zn=(pc[:,2]-z0)/sz
    Ac=np.stack([np.ones(len(xn)),xn,zn],axis=1)
    res=hc-Ac@beta

    pos=max(0.,float(np.quantile(res,.90)))
    neg=max(0.,float(-np.quantile(res,.10)))
    excursion=max(pos,neg)
    snr=excursion/max(sigma,.004)
    context_quality=float(np.exp(-sigma/.025))
    amp_term=float(np.tanh(excursion/.025))
    snr_term=float(np.tanh(snr/3.0))
    score=amp_term*(.50+.50*snr_term)*context_quality

    return dict(
        score=float(score),
        sigma_cm=float(100*sigma),
        excursion_cm=float(100*excursion),
        snr=float(snr),
    )

def pairwise_iou(rects):
    r=np.asarray(rects,np.float32)
    if len(r)==0:
        return np.zeros((0,0),np.float32)
    ix1=np.maximum(r[:,None,0],r[None,:,0])
    iy1=np.maximum(r[:,None,1],r[None,:,1])
    ix2=np.minimum(r[:,None,2],r[None,:,2])
    iy2=np.minimum(r[:,None,3],r[None,:,3])
    inter=np.maximum(0.,ix2-ix1)*np.maximum(0.,iy2-iy1)
    area=np.maximum(1.,(r[:,2]-r[:,0])*(r[:,3]-r[:,1]))
    union=area[:,None]+area[None,:]-inter
    return np.divide(
        inter,union,out=np.zeros_like(inter,dtype=np.float32),where=union>0
    )

def nms_rank(scores,rects,thr=NMS_THR):
    iom=pairwise_iou(rects)
    order=np.argsort(-np.asarray(scores,float),kind="mergesort")
    suppressed=np.zeros(len(order),bool)
    # candidate-space suppression
    suppressed=np.zeros(len(rects),bool)
    keep=[]
    for j in order:
        j=int(j)
        if suppressed[j]:
            continue
        keep.append(j)
        suppressed|=(iom[j]>=thr)
    return np.asarray(keep,np.int32)

def geometry_peak(hmap,valid,rect):
    H,W=hmap.shape
    x1,y1,x2,y2=map(int,rect)
    sub=np.abs(hmap[y1:y2,x1:x2]).astype(np.float32)
    vm=valid[y1:y2,x1:x2]&np.isfinite(sub)

    if sub.size==0 or vm.sum()<5:
        return (float((x1+x2)/2),float((y1+y2)/2))

    a=np.where(vm,sub,0.0)
    a=cv2.GaussianBlur(a,(5,5),0)

    vals=a[vm]
    q=float(np.quantile(vals,.92)) if len(vals) else 0.
    yy,xx=np.where(vm&(a>=q))
    if len(xx)==0:
        j=np.argmax(a)
        py,px=np.unravel_index(j,a.shape)
        return float(x1+px),float(y1+py)

    w=a[yy,xx]+1e-6
    px=float(np.sum((xx+x1)*w)/np.sum(w))
    py=float(np.sum((yy+y1)*w)/np.sum(w))
    return px,py

def e52_coarse_pool(test,e):
    set_repo(REPOS[test])
    seq=str(e["seq"]); ts=str(e["ts"])
    W,H,R1,P1,fb,m1,m0,K1,D1=calibration(seq)

    left=cv2.imread(str(download(e["L"])),cv2.IMREAD_COLOR)
    right=cv2.imread(str(download(e["R"])),cv2.IMREAD_COLOR)
    if left is None or right is None:
        raise RuntimeError("stereo image unreadable")

    left=cv2.resize(left,(W,H),interpolation=cv2.INTER_AREA)
    right=cv2.resize(right,(W,H),interpolation=cv2.INTER_AREA)
    Lc=cv2.remap(left,*m1,cv2.INTER_LINEAR)
    Rc=cv2.remap(right,*m0,cv2.INTER_LINEAR)

    L=cv2.cvtColor(Lc,cv2.COLOR_BGR2GRAY)
    R=cv2.cvtColor(Rc,cv2.COLOR_BGR2GRAY)
    z=nominal_depth(L,R,fb)

    stable=sum((j+1)*ord(c) for j,c in enumerate(seq_name(seq)+":"+ts))
    rr=np.random.default_rng(int(SEED)+15000+stable)
    pl=global_plane(z,P1,rr)
    if pl is None:
        raise RuntimeError("global stereo plane absent")

    n,d,_=pl
    valid=np.isfinite(z)&(z>1)&(z<45)
    xyz=depth_to_xyz(z,P1)
    hmap=np.full(z.shape,np.nan,np.float32)
    hmap[valid]=(xyz[valid]@n+d).astype(np.float32)
    yy=np.indices(z.shape)[0]
    road=valid&(yy>int(.50*H))&(np.abs(hmap)<1.2)

    cand=[]
    for rect in proposal_rects(H,W):
        x1,y1,x2,y2=rect
        if float(road[y1:y2,x1:x2].mean())<.28:
            continue
        base=global_base_score(hmap,z,valid,road,rect)
        lp=local_plane_locked(xyz,hmap,road,rect)
        if base is None and lp is None:
            continue
        cand.append((
            rect,
            float(base or 0.0),
            float(lp["score"] if lp else 0.0)
        ))

    if not cand:
        raise RuntimeError("no geometric candidates")

    rects=np.asarray([x[0] for x in cand],np.int32)
    sb=np.asarray([x[1] for x in cand],float)
    sl=np.asarray([x[2] for x in cand],float)

    kb=nms_rank(sb,rects)
    kl=nms_rank(sl,rects)

    base_rank=np.full(len(rects),999999,np.int32)
    local_rank=np.full(len(rects),999999,np.int32)
    for r,j in enumerate(kb,1):
        base_rank[int(j)]=r
    for r,j in enumerate(kl,1):
        local_rank[int(j)]=r

    midx=np.unique(np.concatenate([kb[:120],kl[:120]])).astype(np.int32)
    pool=rects[midx]
    rank=np.minimum(base_rank[midx],local_rank[midx])
    order=np.argsort(rank,kind="mergesort")
    pool=pool[order][:E52_MAX_CANDS]
    rank=rank[order][:E52_MAX_CANDS]

    pos=np.asarray([geometry_peak(hmap,valid,r) for r in pool],np.float32)
    rgb=cv2.cvtColor(Lc,cv2.COLOR_BGR2RGB)
    return pool.astype(np.int32),rank.astype(np.int32),pos,hmap,valid,rgb

def e52_center(rect):
    x1,y1,x2,y2=map(float,rect)
    return ((x1+x2)/2.,(y1+y2)/2.)

def e52_random(rect,seed,key):
    x1,y1,x2,y2=map(int,rect)
    h=int(hashlib.sha1((str(seed)+"|"+str(key)).encode()).hexdigest()[:12],16)
    rg=np.random.default_rng(h)
    xa=min(x2-1,x1+2); xb=max(xa+1,x2-2)
    ya=min(y2-1,y1+2); yb=max(ya+1,y2-2)
    return (float(rg.uniform(xa,xb)),float(rg.uniform(ya,yb)))

def e52_mask_box(mask,fallback):
    m=np.asarray(mask,bool)
    yy,xx=np.where(m)
    if len(xx)<4:
        return np.asarray(fallback,np.int32)
    H,W=m.shape
    return np.asarray([
        max(0,int(xx.min())),max(0,int(yy.min())),
        min(W,int(xx.max()+1)),min(H,int(yy.max()+1))
    ],np.int32)

def e52_mask_small(mask,fallback,H,W):
    m=np.asarray(mask,np.uint8)
    if int(m.sum())<4:
        m=np.zeros((H,W),np.uint8)
        x1,y1,x2,y2=map(int,fallback)
        m[max(0,y1):min(H,y2),max(0,x1):min(W,x2)]=1
    return cv2.resize(
        m,(E52_MASK_SIDE,E52_MASK_SIDE),
        interpolation=cv2.INTER_NEAREST
    ).astype(np.uint8)

def e53_box_iou_matrix(boxes):
    r=np.asarray(boxes,np.float32).reshape(-1,4)
    ix1=np.maximum(r[:,None,0],r[None,:,0])
    iy1=np.maximum(r[:,None,1],r[None,:,1])
    ix2=np.minimum(r[:,None,2],r[None,:,2])
    iy2=np.minimum(r[:,None,3],r[None,:,3])
    inter=np.maximum(0,ix2-ix1)*np.maximum(0,iy2-iy1)
    a=np.maximum(1,(r[:,2]-r[:,0])*(r[:,3]-r[:,1]))
    u=a[:,None]+a[None,:]-inter
    return np.divide(inter,u,out=np.zeros_like(inter),where=u>0)

def e53_mask_iou_matrix(masks):
    m=np.asarray(masks,bool).reshape(len(masks),-1).astype(np.uint8)
    inter=m.astype(np.int32)@m.astype(np.int32).T
    area=m.sum(1).astype(np.int32)
    u=area[:,None]+area[None,:]-inter
    return np.divide(inter,u,out=np.zeros_like(inter,dtype=np.float32),where=u>0)

def e53_iou_one_box(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    ix1=max(a[0],b[0]); iy1=max(a[1],b[1])
    ix2=min(a[2],b[2]); iy2=min(a[3],b[3])
    inter=max(0.,ix2-ix1)*max(0.,iy2-iy1)
    aa=max(1.,(a[2]-a[0])*(a[3]-a[1]))
    bb=max(1.,(b[2]-b[0])*(b[3]-b[1]))
    return float(inter/(aa+bb-inter+1e-9))

def e53_perimeter(mask):
    m=np.asarray(mask,np.uint8)
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    return float(sum(cv2.arcLength(c,True) for c in cs))

def e53_feature_matrix(coarse,boxes5,sam5,masks5):
    boxes=np.asarray(boxes5,np.float32).reshape(15,4)
    sam=np.asarray(sam5,np.float32).reshape(15)
    masks=np.asarray(masks5,np.uint8).reshape(15,E52_MASK_SIDE,E52_MASK_SIDE)
    source=np.repeat(np.arange(5),3)
    midx=np.tile(np.arange(3),5)

    MI=e53_mask_iou_matrix(masks)
    BI=e53_box_iou_matrix(boxes)

    c=np.asarray(coarse,float)
    cw=max(2.,c[2]-c[0]); ch=max(2.,c[3]-c[1])
    ccx=(c[0]+c[2])/2.; ccy=(c[1]+c[3])/2.
    carea=cw*ch

    coord_med=np.median(boxes,axis=0)
    src_sam_mean=np.array([sam[source==s].mean() for s in range(5)],float)
    src_sam_std=np.array([sam[source==s].std() for s in range(5)],float)

    sam_mean=float(sam.mean()); sam_std=float(sam.std()+1e-6)
    order=np.argsort(-sam,kind="mergesort")
    sam_rank=np.empty(15,float)
    sam_rank[order]=np.arange(15)/14.

    rows=[]
    full_names=None
    for i in range(15):
        b=boxes[i]
        bw=max(1.,b[2]-b[0]); bh=max(1.,b[3]-b[1]); ba=bw*bh
        bx=(b[0]+b[2])/2.; by=(b[1]+b[3])/2.
        area=float(masks[i].sum())
        per=e53_perimeter(masks[i])
        yy,xx=np.where(masks[i]>0)
        if len(xx):
            mw=max(1,int(xx.max()-xx.min()+1))
            mh=max(1,int(yy.max()-yy.min()+1))
            fill=area/max(1.,mw*mh)
        else:
            fill=0.
        compact=(4*np.pi*area/(per*per+1e-6)) if per>0 else 0.

        mi=MI[i].copy(); bi=BI[i].copy()
        mi_no=np.delete(mi,i); bi_no=np.delete(bi,i)

        src_support=[]
        for thr in (.30,.50,.70):
            fam=0
            for s in range(5):
                idx=np.where(source==s)[0]
                if np.any(MI[i,idx]>=thr):
                    fam+=1
            src_support.append(fam/5.)

        geom_idx=np.where(source==0)[0]
        geom_agree=float(MI[i,geom_idx].max())

        onehot_src=[1. if source[i]==s else 0. for s in range(5)]
        onehot_mid=[1. if midx[i]==m else 0. for m in range(3)]

        # Tier 1 — SAM / source only.
        f_sam=[
            float(sam[i]),
            float((sam[i]-sam_mean)/sam_std),
            float(1.-sam_rank[i]),
            float(sam[i]-src_sam_mean[source[i]]),
            float(src_sam_std[source[i]]),
            *onehot_src,*onehot_mid,
        ]
        names_sam=[
            "sam","sam_z_candidate","sam_rank_score",
            "sam_minus_source_mean","source_sam_std",
            *[f"src_{s}" for s in range(5)],
            *[f"maskidx_{m}" for m in range(3)],
        ]

        # Tier 2 — box/mask shape and consensus.
        f_shape=f_sam+[
            float((bx-ccx)/cw),float((by-ccy)/ch),
            float(np.log(bw/cw+1e-6)),float(np.log(bh/ch+1e-6)),
            float(np.log(ba/carea+1e-6)),
            e53_iou_one_box(b,c),
            float(area/(E52_MASK_SIDE*E52_MASK_SIDE)),
            float(fill),float(compact),
            float(mi_no.mean()),float(mi_no.max()),float(np.median(mi_no)),
            float((mi_no>=.30).mean()),float((mi_no>=.50).mean()),float((mi_no>=.70).mean()),
            float(bi_no.mean()),float(bi_no.max()),float(np.median(bi_no)),
        ]
        names_shape=names_sam+[
            "dx_coarse","dy_coarse","log_w_ratio","log_h_ratio","log_area_ratio",
            "box_iou_coarse","mask_area_frac","mask_fill","mask_compactness",
            "mask_iou_mean","mask_iou_max","mask_iou_median",
            "mask_support30","mask_support50","mask_support70",
            "box_iou_mean","box_iou_max","box_iou_median",
        ]

        # Tier 3 — bank-relative/source-diversity.
        dmed=np.sqrt(
            (((b[0]+b[2])/2.-(coord_med[0]+coord_med[2])/2.)/cw)**2+
            (((b[1]+b[3])/2.-(coord_med[1]+coord_med[3])/2.)/ch)**2
        )
        f_full=f_shape+[
            float(src_support[0]),float(src_support[1]),float(src_support[2]),
            float(geom_agree),float(dmed),
            float(abs(np.log(bw/max(1.,coord_med[2]-coord_med[0])+1e-6))),
            float(abs(np.log(bh/max(1.,coord_med[3]-coord_med[1])+1e-6))),
        ]
        names_full=names_shape+[
            "source_support30","source_support50","source_support70",
            "geom_prompt_agreement","dist_to_bank_median",
            "abs_log_w_vs_median","abs_log_h_vs_median",
        ]

        rows.append((f_sam,f_shape,f_full))
        full_names=(names_sam,names_shape,names_full)

    mats={
        "F_SAM":np.asarray([r[0] for r in rows],np.float32),
        "F_SHAPE":np.asarray([r[1] for r in rows],np.float32),
        "F_FULL":np.asarray([r[2] for r in rows],np.float32),
    }
    names={
        "F_SAM":full_names[0],
        "F_SHAPE":full_names[1],
        "F_FULL":full_names[2],
    }
    return mats,names

def e53_iou_matrix(rects,gt):
    r=np.asarray(rects,np.float32).reshape(-1,4)
    g=np.asarray(gt,np.float32).reshape(-1,4)
    if len(r)==0 or len(g)==0:
        return np.zeros((len(r),len(g)),np.float32)
    ix1=np.maximum(r[:,None,0],g[None,:,0])
    iy1=np.maximum(r[:,None,1],g[None,:,1])
    ix2=np.minimum(r[:,None,2],g[None,:,2])
    iy2=np.minimum(r[:,None,3],g[None,:,3])
    inter=np.maximum(0,ix2-ix1)*np.maximum(0,iy2-iy1)
    ar=np.maximum(1,(r[:,2]-r[:,0])*(r[:,3]-r[:,1]))
    ag=np.maximum(1,(g[:,2]-g[:,0])*(g[:,3]-g[:,1]))
    return inter/(ar[:,None]+ag[None,:]-inter+1e-9)
