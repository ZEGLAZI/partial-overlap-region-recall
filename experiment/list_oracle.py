"""Exact labelled list optima for an audit, with constructive candidate-index witnesses."""
from pathlib import Path
import argparse
import csv
import json

import numpy as np
from selection import overlap

ROOT=Path(__file__).resolve().parent


def options(bits, permitted):
    by_hit={}
    for j in np.flatnonzero(permitted):
        by_hit.setdefault(int(bits[j]), int(j))
    return list(by_hit.items())


def advance(states, win, choices, allow_skip, cap):
    new=dict(states) if allow_skip else {}
    for mask, path in states.items():
        if len(path)==cap:
            continue
        for extra, j in choices:
            mask2=mask|extra
            old=new.get(mask2)
            if old is None or len(path)+1<len(old):
                new[mask2]=path+(15*win+j,)
    return new


def choose(states, cap):
    return min(((mask,path) for mask,path in states.items() if len(path)<=cap),
               key=lambda a:(-a[0].bit_count(),len(a[1]),a[1]))


def solve(q, threshold, budgets):
    n=q.shape[-1]
    if n <= 63:
        weights = 1 << np.arange(n, dtype=np.int64)
    else:
        weights = np.array([1 << j for j in range(n)], dtype=object)
    bit=(q>=threshold).astype(np.int64) @ weights
    mask_value=q.max(axis=2, initial=0.)
    window_max=mask_value.max(axis=1)
    all_options=[options(bit[i],np.ones(15,dtype=bool)) for i in range(60)]
    best_options=[options(bit[i],mask_value[i]==window_max[i]) for i in range(60)]
    bank_mask=int(np.bitwise_or.reduce(bit,axis=None))
    def optimal(rows):
        states={0:()}
        for i,chs in enumerate(rows):
            states=advance(states,i,chs,True,max(budgets))
        return {k:choose(states,k) for k in budgets}
    exact=optimal(all_options)
    best_local=optimal(best_options)
    result=[]
    for k in budgets:
        cutoff=np.sort(window_max)[-k]
        mandatory=np.flatnonzero(window_max>cutoff)
        optional=np.flatnonzero(window_max==cutoff)
        states={0:()}
        for indices, skip in ((mandatory,False),(optional,True)):
            for i in indices:
                states=advance(states,int(i),best_options[i],skip,k)
        greedy=choose(states,k)
        # Fill equal-score windows to exhibit a valid top-k list, preserving coverage.
        path=list(greedy[1]); used={i//15 for i in path}
        for i in optional:
            if len(path)==k:
                break
            if int(i) not in used:
                path.append(15*int(i)+best_options[i][0][1])
        assert len(path)==k
        for name,(mask,ids) in [('any',exact[k]),('best_local',best_local[k]),('true_iou_order',(greedy[0],tuple(path)))]:
            observed=0
            for cid in ids:
                observed |= int(bit[cid//15,cid%15])
            assert observed==mask and len({cid//15 for cid in ids})==len(ids)<=k
            if name=='true_iou_order':
                assert all(mask_value[cid//15,cid%15]==window_max[cid//15]>=cutoff for cid in ids)
                assert set(mandatory).issubset({cid//15 for cid in ids})
            result.append((k,name,mask,ids,bank_mask))
        assert greedy[0].bit_count()<=best_local[k][0].bit_count()<=exact[k][0].bit_count()<=bank_mask.bit_count()
    return result


def main(dest):
    with np.load(ROOT/'inputs/candidate_banks.npz',allow_pickle=False) as r:
        raw,groups,keys=r['boxes'],r['groups'],r['keys']
        gt,ptr=r['gt'],r['offsets']
    rows=[]
    for i in np.flatnonzero(np.isin(groups,['B1','B23','ITALY'])):
        targets=gt[ptr[i]:ptr[i+1]]
        value=overlap(raw[i],targets).reshape(60,15,len(targets))
        for t in (.5,.7):
            for k,mode,mask,ids,bank in solve(value,t,(5,10,20)):
                rows.append(dict(group=groups[i],key=keys[i],n=len(targets),threshold=t,k=k,
                                 policy=mode,bank=bank.bit_count(),hits=mask.bit_count(),
                                 bitmask=mask,ids=' '.join(map(str,ids))))
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/'oracle_witnesses.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print(f'Verified {len(rows)} exact list optima and witnesses.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    main(p.parse_args().out)
