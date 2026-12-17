"""Profile the archived arbitrary-shape subproblems and verify the resulting workload table."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from analyse import csv_out,read,tex_out
from joint_cells import atoms,checked,constraints,frames,solve
from overlap_bounds import area,common
from rectangle_bounds import ROOT

PROFILE=ROOT/'external/cell_generation_profile.json'
PROOFS=ROOT/'external/joint_cell_certificates.json'

def problems(dest):
    proofs=json.loads(PROOFS.read_text('utf8'))
    by_key={}
    for name in sorted(proofs):
        k,component,t,j=name.split(':')
        by_key.setdefault(k,[]).append((name,int(component),tuple(map(int,t.split('/'))),int(j)))
    for group,k,pr,f,r,gt in frames(dest):
        if k not in by_key: continue
        coords=np.vstack((f,r))
        x=np.unique(np.r_[0,1280,coords[:,[0,2]].ravel()])
        y=np.unique(np.r_[0,1282,coords[:,[1,3]].ravel()])
        grid=(len(x)-1)*(len(y)-1)
        m,cap=atoms(f,r)
        sizes=area(gt);observed=common(f,gt)
        for name,c,(p,q),j in by_key[k]:
            s=sizes[c]
            cut=(p*(s+area(r))+p+q-1)//(p+q)
            M,b=constraints(m,len(f),s,observed[:,c],cut,j)
            rec=dict(id=name,key=k,component=c,threshold=p/q,group=group,primary=pr,
                     grid_cells=grid,classes=len(cap),inequalities=len(b),kind=proofs[name]['type'])
            assert checked(proofs[name],M,b,cap)==(rec['kind']=='witness')
            yield rec,M,b,cap

def measure(dest,target):
    import scipy
    cases=list(problems(dest))
    # Warm up both imports and HiGHS before the measured passes.
    solve(*cases[0][1:])
    logs={rec['id']:[] for rec,_,_,_ in cases}
    for repeat in range(3):
        work=cases if repeat%2==0 else list(reversed(cases))
        for rec,M,b,cap in work:
            diag={}
            start=perf_counter_ns()
            cert=solve(M,b,cap,diag)
            generated=perf_counter_ns()
            for _ in range(12):
                feasible=checked(cert,M,b,cap)
            finished=perf_counter_ns()
            assert cert['type']==rec['kind'] and feasible==(cert['type']=='witness')
            logs[rec['id']].append(dict(build_ns=generated-start,verify_batch_ns=finished-generated,
                                         integer_solver=diag['integer_solver']))
    metadata=dict(repetitions=3,checks_per_batch=12,system=platform.platform(),cpu=platform.processor(),
                  python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,measurements=logs)
    target.write_text(json.dumps(metadata,separators=(',',':'),sort_keys=True)+'\n','utf8')

def sumrow(records):
    layouts={r['key']:(r['grid_cells'],r['classes']) for r in records}
    dims=np.array(list(layouts.values()))
    gen=np.asarray([r['build_us'] for r in records])/1000
    checks=[r['check_us'] for r in records]
    return [len(layouts),len(records),f'{np.median(dims[:,0]):,.1f}'.removesuffix('.0'),f'{np.median(dims[:,1]):g}',
        sum(r['integer_solver'] for r in records),f'{np.median(gen):.2f}/{np.percentile(gen,90):.2f}',
        f'{np.median(checks):.1f}/{np.percentile(checks,90):.1f}']

def evaluate(dest,tables,profile):
    data=json.loads(profile.read_text('utf8'))
    rows=[]
    for rec,_,_,_ in problems(dest):
        v=data['measurements'][rec['id']]
        assert len(v)==data['repetitions']==3 and data['checks_per_batch']==12
        assert all(type(a['integer_solver']) is bool and a['build_ns']>0 and a['verify_batch_ns']>0 for a in v)
        assert len({a['integer_solver'] for a in v})==1
        rec.update(integer_solver=int(v[0]['integer_solver']),
                   build_us=float(np.median([a['build_ns'] for a in v]))/1000,
                   check_us=float(np.median([a['verify_batch_ns'] for a in v]))/(12000))
        rows.append(rec)
    assert {r['id'] for r in rows}==set(data['measurements'])
    csv_out(dest/'cell_certificate_workload.csv',rows)
    table=[]
    for name,test in [('CARD',lambda r:r['group']!='FAN'),('Pothole, all',lambda r:r['group']=='FAN')]:
        for t in (.5,.7):
            rr=[r for r in rows if test(r) and r['threshold']==t]
            if rr: table.append([name,f'{t:.2f}',*sumrow(rr)])
    table.append(['Combined','Both',*sumrow(rows)])
    tex_out(tables/'decision_cell_workload.tex',table)
    print('Subproblems and timings:',table)
    print('unique layouts',len({r['key'] for r in rows}),'; generators by type',
          {k:sum(r['kind']==k for r in rows) for k in ('witness','infeasible')},
          '; maximum grid/classes',max(r['grid_cells'] for r in rows),max(r['classes'] for r in rows))
    for k in ('grid_cells','classes'):
        distinct={r['key']:r[k] for r in rows}
        print(k,np.percentile(list(distinct.values()),[0,50,90,100]))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    p.add_argument('--profile',type=Path,default=PROFILE)
    p.add_argument('--measure',action='store_true',help='Measure generation using the local SciPy installation')
    args=p.parse_args()
    if args.measure: measure(args.out,args.profile)
    evaluate(args.out,args.tables,args.profile)
