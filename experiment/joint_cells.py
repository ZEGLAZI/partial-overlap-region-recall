"""Geometric feasibility with joint integer pixel counts; replay certificates using only NumPy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from analyse import csv_out,read,tex_out
from overlap_bounds import area,bounds,common
from rectangle_bounds import card,ROOT,THRESHOLDS
from prefix_schedule import saved_lists
from selection import padded

def frames(dest):
    keys,groups,_,folds,boxes,targets=card()
    fgeom=dict(np.load(ROOT/'external/fan_geometry.npz'))
    fbank=dict(np.load(ROOT/'external/fan_candidates.npz'))
    fan_gt=[fgeom['boxes'][a:z] for a,z in zip(fgeom['offsets'],fgeom['offsets'][1:])]
    for ks,gs,pr,fs,bs,gt,n in [
        (keys,groups,np.ones(len(keys)),folds,boxes,targets,'response_ids'),
        (fbank['keys'],['FAN']*len(fan_gt),fgeom['primary'],[-1]*len(fan_gt),fbank['boxes'],fan_gt,'fan_ids')]:
        lists=saved_lists(dest/(n+'.npz'))
        for i,k in enumerate(ks):
            cal=padded(bs[i],int(fs[i]))
            yield str(gs[i]),str(k),int(pr[i]),cal[lists[k,'all60'][1]],cal[lists[k,'joint'][1]],gt[i]

def atoms(full,reduced,width=1280,height=1282):
    boxes=np.vstack((full,reduced)).astype(int)
    xs=np.unique(np.r_[0,width,boxes[:,[0,2]].ravel()])
    ys=np.unique(np.r_[0,height,boxes[:,[1,3]].ravel()])
    flag_type = np.int64 if len(boxes) <= 63 else object
    flags=np.zeros((len(xs)-1,len(ys)-1),dtype=flag_type)
    for i,(l,b,r,t) in enumerate(boxes):
        a,c=np.searchsorted(xs,[l,r]); e,f=np.searchsorted(ys,[b,t])
        flags[a:c,e:f]|=1<<i
    keys,index=np.unique(flags.ravel(),return_inverse=True)
    capacity=np.zeros(len(keys),dtype=np.int64)
    np.add.at(capacity,index,np.multiply.outer(np.diff(xs),np.diff(ys)).ravel())
    membership=((keys[None,:]>>np.arange(len(boxes))[:,None])&1).astype(np.int64)
    assert capacity.sum()==width*height and np.array_equal(membership@capacity,area(boxes))
    return membership,capacity

def constraints(m,n,s,measured,cut,j):
    eq=np.vstack((np.ones(m.shape[1],dtype=np.int64),m[:n]))
    rhs=np.r_[s,measured]
    if j<0:                        # Every reduced box must miss
        return np.vstack((eq,-eq,m[n:])),np.r_[rhs,-rhs,cut-1]
    return np.vstack((eq,-eq,-m[n+j])),np.r_[rhs,-rhs,-cut[j]]

def checked(cert,M,b,cap):
    raw=cert['v']
    if not isinstance(raw,list) or any(type(value) is not int for value in raw):
        raise ValueError('Certificate entries must be explicit integers')
    # The archived values fit signed int64. Use unbounded integer arithmetic if a
    # coefficient could overflow a matrix product or the subsequent dot product.
    limit=np.iinfo(np.int64).max
    worst=max((abs(value) for value in raw),default=0)*max(len(raw),1)
    bound=max(1,sum(map(int,cap)),max((abs(int(x)) for x in b),default=0))
    values=np.asarray(raw,dtype=object if worst*bound>limit else np.int64)
    if cert['type']=='witness':
        if len(values)!=len(cap) or not ((values>=0)&(values<=cap)).all() or not (M@values<=b).all():
            raise ValueError('Invalid integer pixel-count witness')
        return True
    if cert['type']!='infeasible' or len(values)!=len(b) or (values<0).any():
        raise ValueError('Invalid inequality multipliers')
    # A nonnegative integer combination of the inequalities contradicts the cell capacities.
    if int(np.minimum(0,values@M)@cap)<=int(values@b):
        raise ValueError('Unverified infeasibility claim')
    return False

def solve(M,b,cap,diagnostics=None):
    """Propose an integer witness or a dual contradiction for this relaxation.
    A failure to construct a checkable certificate raises; it never certifies infeasibility.
    """
    if diagnostics is not None:
        diagnostics['integer_solver']=False
    from scipy.optimize import linprog,milp,Bounds,LinearConstraint
    aux=np.column_stack((M,-np.ones(len(b))))
    out=linprog(np.r_[np.zeros(len(cap)),1],A_ub=aux,b_ub=b,
                bounds=[(0,int(u)) for u in cap]+[(0,None)],method='highs')
    if not out.success:
        raise RuntimeError(out.message)
    if out.x[-1]>1e-7:
        for scale in (10,100,1000,10000,100000,1000000):
            y=np.rint(-scale*out.ineqlin.marginals).astype(np.int64)
            if (np.minimum(0,y@M)@cap)>y@b:
                cert=dict(type='infeasible',v=y.tolist())
                assert not checked(cert,M,b,cap)
                return cert
        raise ArithmeticError('Could not reconstruct an exact infeasibility certificate')
    x=np.rint(out.x[:-1]).astype(np.int64)
    if not (M@x<=b).all():
        if diagnostics is not None:
            diagnostics['integer_solver']=True
        out=milp(np.zeros(len(cap)),integrality=np.ones(len(cap)),bounds=Bounds(0,cap),
                 constraints=LinearConstraint(M,-np.inf,b))
        if not out.success:
            raise RuntimeError('An exact integer-infeasibility proof is required for this record')
        x=np.rint(out.x).astype(np.int64)
    cert=dict(type='witness',v=x.tolist())
    assert checked(cert,M,b,cap)
    return cert

def verify_small():
    """Compare every attainable area/anchor/decision record to all 64 binary masks."""
    from itertools import product
    width,height=3,2
    full=np.array([[0,0,2,2],[1,1,3,2]])
    sets=[np.array([[1,0,3,2],[0,1,2,2]]),np.array([[0,0,2,1]])]
    pixels=np.array([(x,y,x+1,y+1) for x in range(width) for y in range(height)])
    for reduced in sets:
        m,cap=atoms(full,reduced,width,height)
        pixel_matrix=common(np.vstack((full,reduced)),pixels)
        for p,q in THRESHOLDS:
            def records(matrix,capacities):
                out=set()
                for counts in product(*(range(int(c)+1) for c in capacities)):
                    v=np.asarray(counts);hits=matrix@v;s=int(v.sum())
                    threshold=(p*(s+area(reduced))+p+q-1)//(p+q)
                    out.add((s,*hits[:len(full)],bool((hits[len(full):]>=threshold).any())))
                return out
            assert records(m,cap)==records(pixel_matrix,np.ones(len(pixels),dtype=int))

def run(dest,tables,generate=False):
    verify_small()
    proof_file=ROOT/'external/joint_cell_certificates.json'
    proofs={} if generate else json.loads(proof_file.read_text('utf8'))
    seen=set()
    rect={(r['key'],int(r['component']),float(r['threshold'])):r for r in read(dest/'rectangle_bound_regions.csv')}
    rows=[]
    for group,k,pr,f,r,gt in frames(dest):
        sizes=area(gt);measured=common(f,gt)
        _,hi=bounds(f,r,sizes,measured)
        model=None
        for i,s in enumerate(sizes):
            for p,q in THRESHOLDS:
                ref=rect[k,i,p/q]
                rstat=ref['rectangle_status']; single=ref['area_status']
                status=single
                if single=='unresolved' and rstat=='ambiguous':
                    status='ambiguous'             # Two rectangular witnesses are also pixel-set witnesses.
                elif single=='unresolved':
                    if model is None: model=atoms(f,r)
                    m,cap=model
                    cut=(p*(s+area(r))+p+q-1)//(p+q)
                    js=[-1] if rstat=='hit' else np.flatnonzero(hi[:,i]>=cut)
                    status=rstat
                    for j in js:
                        name=f'{k}:{i}:{p}/{q}:{j}'
                        M,b=constraints(m,len(f),s,measured[:,i],cut,j)
                        if generate: proofs[name]=solve(M,b,cap)
                        seen.add(name)
                        if checked(proofs[name],M,b,cap):
                            status='ambiguous';break
                assert rstat=='ambiguous' or status in ('ambiguous',rstat)
                rows.append(dict(group=group,key=k,primary=pr,component=i,threshold=p/q,
                                 single=single,joint_pixels=status,rectangle=rstat))
    assert seen==set(proofs)
    if generate:
        proof_file.write_text(json.dumps(proofs,separators=(',',':'),sort_keys=True)+'\n','utf8')
    csv_out(dest/'joint_cell_regions.csv',rows)
    display=[]
    for group,caption in [('CARD','CARD'),('Fan55','Pothole, published'),('Fan67','Pothole, all')]:
        for t in (.5,.7):
            rr=[v for v in rows if v['threshold']==t and
                ((group=='CARD' and v['group']!='FAN') or (group!='CARD' and v['group']=='FAN' and (group=='Fan67' or v['primary'])))]
            counts=[Counter(x[z] for x in rr) for z in ('single','joint_pixels','rectangle')]
            display.append([caption,f'{t:.2f}',len(rr)]+[f"{u['hit']} / {u['miss']}" for u in counts])
            print(group,t,counts)
    tex_out(tables/'decision_joint_cells.tex',display)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    parser.add_argument('--generate',action='store_true',help='Regenerate witnesses and inequality multipliers using SciPy')
    args=parser.parse_args()
    run(args.out,args.tables,args.generate)
