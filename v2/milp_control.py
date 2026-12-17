"""Obtain independent witnesses by a mixed-integer formulation (requires SciPy)."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from grid_controls import exhaustive,milp_examples,pixels,shapes,sweep,validate

def unit(indices):
    return {i:1 for i in indices}

def integer_model(frame,target,scale,threshold):
    p,q=threshold
    upper=[]; integer=[]; rows=[]
    def variable(limit=1,binary=True):
        index=len(upper)
        upper.append(limit)
        integer.append(int(binary))
        return index
    def constrain(coeff,lo=-np.inf,hi=np.inf):
        rows.append((coeff,lo,hi))

    xs={}; ys={}
    for w,h in shapes(frame,target):
        horizontal={variable(): (x,x+w) for x in range(frame['width']-w+1)}
        vertical={variable(): (y,y+h) for y in range(frame['height']-h+1)}
        xs.update(horizontal); ys.update(vertical)
        constrain({**unit(horizontal),**{i:-1 for i in vertical}},0,0)
    constrain(unit(xs),1,1)
    def lengths(intervals,start,stop):
        return {i:max(0,min(right,stop)-max(left,start)) for i,(left,right) in intervals.items()}

    tested={'first':[],'second':[]}
    for field in ('anchors','first','second'):
        for j,box in enumerate(frame[field]):
            horizontal=lengths(xs,box[0],box[2])
            vertical=lengths(ys,box[1],box[3])
            ymax=max(vertical.values())
            v=variable(ymax,False)
            constrain({**vertical,v:-1},0,0)
            bits={}; product={}
            for k in range(max(horizontal.values()).bit_length()):
                bit=variable()
                part=variable(ymax,False)
                bits[bit]=-(1<<k); product[part]=1<<k
                constrain({part:1,bit:-ymax},hi=0)
                constrain({part:1,v:-1},hi=0)
                constrain({part:1,v:-1,bit:-ymax},lo=-ymax)
            constrain({**horizontal,**bits},0,0)
            total=pixels(box)+target['area']
            maximum=min(pixels(box),target['area'])
            if field=='anchors':
                z=target['values'][j]
                def forward(i):
                    return (2*scale*i+total-i)//(2*(total-i)) if scale else i
                valid=[i for i in range(maximum+1) if forward(i)==z]
                if not valid:
                    return {}
                constrain(product,valid[0],valid[-1])
            else:
                hit=variable(); tested[field].append(hit)
                cut=(p*total+p+q-1)//(p+q)
                constrain({**product,hit:-cut},lo=0)
                constrain({**product,hit:-max(0,maximum-cut+1)},hi=cut-1)
    answer={}
    for code in range(4):
        complete=list(rows)
        for flag,field in zip(divmod(code,2),('first','second')):
            complete.append((unit(tested[field]),int(flag),np.inf if flag else 0))
        indices=[]; columns=[]; coeffs=[]; lower=[]; higher=[]
        for n,(coeff,lo,hi) in enumerate(complete):
            lower.append(lo); higher.append(hi)
            for idx,value in coeff.items():
                if value:
                    indices.append(n); columns.append(idx); coeffs.append(value)
        matrix=coo_matrix((coeffs,(indices,columns)),shape=(len(complete),len(upper)),dtype=float).tocsc()
        sol=milp(np.zeros(len(upper)),integrality=integer,bounds=Bounds(np.zeros(len(upper)),upper),
                 constraints=LinearConstraint(matrix,lower,higher),options={'mip_rel_gap':0,'time_limit':30.0})
        if sol.status==2:
            continue
        if not sol.success:
            raise RuntimeError(f'No conclusive solve for pair {code}: {sol.message}')
        left,right=next(interval for i,interval in xs.items() if sol.x[i]>0.5)
        top,bottom=next(interval for i,interval in ys.items() if sol.x[i]>0.5)
        answer[code]=[left,top,right,bottom]
    return answer

def run(dest,reps):
    if dest.exists():
        raise FileExistsError('Choose a new results directory')
    dest.mkdir(parents=True)
    bank={}
    solvers=[('sweep',sweep),('enumeration',exhaustive),('milp',integer_model)]
    warm=next(milp_examples())[1]
    for _,solve in solvers:
        solve(*warm)
    with (dest/'milp_runs.csv').open('w',newline='',encoding='ascii') as f:
        rows=csv.writer(f)
        rows.writerow(('record','repetition','solver','milliseconds','mask'))
        for idx,(name,case) in enumerate(milp_examples()):
            expected=set(exhaustive(*case))
            for rep in range(reps):
                k=(idx+rep)%len(solvers)
                for algorithm,method in solvers[k:]+solvers[:k]:
                    begin=time.perf_counter_ns()
                    out=method(*case)
                    dt=(time.perf_counter_ns()-begin)/1e6
                    assert set(out)==expected,(name,algorithm,expected,set(out))
                    validate(*case,out)
                    if algorithm=='milp' and rep==0:
                        bank[name]=out
                    rows.writerow((name,rep,algorithm,round(dt,6),sum(1<<j for j in out)))
            f.flush()
    (dest/'milp_witnesses.json').write_text(json.dumps(bank,separators=(',',':'))+'\n',encoding='utf8')
    print('Checked',len(bank),'records with three solvers and',reps,'repetitions per solver.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--repetitions',type=int,default=3)
    args=parser.parse_args()
    if args.repetitions<1:
        parser.error('Use a positive repetition count.')
    run(args.out,args.repetitions)
