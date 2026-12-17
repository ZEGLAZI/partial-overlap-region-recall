"""Compare separate and common-target bounds and replay annotation requests."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT / 'curator'))
from export_mot import area,best,codes,overlap
from replay import Target,THRESHOLDS,REPS,decision,list_order,oracle,quantile,signed,write_csv

def load(path):
    return json.loads(path.read_text('utf8'))

def pair_bounds(mask):
    states = [divmod(pair,2) for pair in mask]
    aa,bb = zip(*states)
    low,high = min(aa)-max(bb), max(aa)-min(bb)
    gap = [a-b for a,b in states]
    lower_gain = int(0 in mask and 3 in mask and 1 not in mask)
    upper_gain = int(0 in mask and 3 in mask and 2 not in mask)
    assert (low+lower_gain,high-upper_gain) == (min(gap),max(gap))
    return low,high,min(gap),max(gap)

def bound_comparison(name,threshold,scale,rows,frames,answer):
    mlo,mhi,slo,shi,jlo,jhi = 0,0,0,0,0,0
    a_hits,b_hits,overlap_free,free_low,free_high = 0,0,0,0,0
    for r in rows:
        key = (r['key'],r['j'])
        states = {int(k) for k in r['witnesses']}
        a,b,l,u = pair_bounds(states)
        first,second = [set(map(tuple,frames[r['key']][k])) for k in ('first','second')]
        nested_low = max(a,0) if second <= first else a
        nested_high = min(b,0) if first <= second else b
        assert a <= nested_low <= l <= u <= nested_high <= b
        mlo+=a; mhi+=b; slo+=nested_low; shi+=nested_high; jlo+=l; jhi+=u
        if not (first & second):
            overlap_free+=1; free_low+=l-a; free_high+=b-u
        c=answer[key]
        assert c in states
        a_hits+=c//2; b_hits+=c%2
    assert jlo<=a_hits-b_hits<=jhi
    return dict(scope=name,threshold=threshold,scale=scale,targets=len(rows),
                first=a_hits,second=b_hits,gap=a_hits-b_hits,marginal_low=mlo,marginal_high=mhi,
                containment_low=slo,containment_high=shi,joint_low=jlo,joint_high=jhi,
                lower_gain=jlo-mlo,upper_gain=mhi-jhi,no_shared_query=overlap_free,
                lower_gain_no_shared_query=free_low,upper_gain_no_shared_query=free_high)

def frame_order(items):
    groups=defaultdict(list)
    for item in items:
        if item.width:
            groups[item.key].append(item)
    frame_keys=sorted(groups,key=lambda key:-sum(r.width for r in groups[key]))
    return [r for key in frame_keys for r in sorted(groups[key],key=lambda t:-t.width)]

def inspect(order,truth,low,high):
    # Only the selected target's answer is read, and only after the stop test.
    checks=loads=0
    previous=None
    opened=set()
    for r in order:
        if decision(low,high) is not None:
            break
        value=truth[r.identity]
        low+=value-r.low
        high+=value-r.high
        checks+=1
        loads+=int(r.key!=previous)
        previous=r.key
        opened.add(r.key)
    assert decision(low,high) is not None
    return checks,loads,len(opened),low,high

def series(name,t,records,public_frames,answer):
    targets=[]
    for r in records:
        signed_values = [signed(int(c)) for c in r['witnesses']]
        targets.append(Target(r['key'],r['j'],min(signed_values),max(signed_values)))
    lower=sum(r.low for r in targets)
    upper=sum(r.high for r in targets)
    file=[r for r in targets if r.width]
    width=sorted(file,key=lambda r:-r.width)
    grouped=frame_order(targets)
    assert set(file)==set(width)==set(grouped)
    truth={r.identity:signed(answer[r.identity]) for r in targets}
    actual=sum(truth.values())
    ideal=oracle(targets,truth,actual,lower,upper)
    def counts(order):
        result=inspect(order,truth,lower,upper)
        n,loads,unique,lo,hi=result
        assert lo<=actual<=hi and decision(lo,hi)==decision(actual,actual)
        assert ideal<=n<=len(file) and unique<=loads<=n
        return result
    base=dict(scope=name,threshold=t,targets=len(targets),frames=len(public_frames),gap=actual,
              low=lower,high=upper,uncertain=len(file),wide=sum(r.width==2 for r in file),oracle=ideal)
    policies=[]
    for kind,order in [('width',width),('file',file),('frame',grouped)]:
        n,m,unique,lo,hi=counts(order)
        policies.append(dict(**base,policy=kind,checks=n,openings=m,distinct=unique,final_low=lo,final_high=hi))
    runs=[]
    for rep in range(REPS):
        shuffled=list_order(file,'random',name,t,rep) if decision(lower,upper) is None else []
        tied=sorted(shuffled,key=lambda r:-r.width)
        first=counts(shuffled)
        second=counts(tied)
        runs.append(dict(scope=name,threshold=t,replicate=rep,random=first[0],random_open=first[1],
                         tied=second[0],tied_open=second[1]))
    summaries=[]
    for policy in ('random','tied'):
        values=[r[policy] for r in runs]
        loads=[r[policy+'_open'] for r in runs]
        summaries.append(dict(**base,policy=policy,orders=len(values),
                              checks05=quantile(values,.05),checks50=quantile(values,.5),
                              checks95=quantile(values,.95),open05=quantile(loads,.05),
                              open50=quantile(loads,.5),open95=quantile(loads,.95)))
    return policies,runs,summaries

def validate_cards(packet,custody):
    cards={(r['key'],r['j']):r for r in custody}
    assert len(cards)==len(custody)
    for f in packet['frames']:
        for j,t in enumerate(f['targets']):
            r=cards.pop((f['key'],j))
            box=r['rect']
            assert 0<=box[0]<box[2]<=f['width'] and 0<=box[1]<box[3]<=f['height']
            assert area(box)==t['area'] and len(f['anchors'])==len(t['values'])
            for anchor,z in zip(f['anchors'],t['values']):
                i,u=overlap(box,anchor)
                assert z==(200*i+u)//(2*u)
            assert best(box,f['first'])==r['a'] and best(box,f['second'])==r['b']
    assert not cards

def run(dest,external_witnesses=None,videos=False):
    for bits in range(1,16):
        pair_bounds({i for i in range(4) if bits & (1<<i)})
    bounds,policies,summaries,runs,scopes=[],[],[],[],[]
    exp=ROOT/'experiment'
    if not videos:
        direct=load(exp/'precision_inputs/direct_decisions.json')
        for scale in (0,100,10):
            frames=load(exp/f'precision_inputs/overlap_{scale}.json')['frames']
            witnesses=load(exp/f'results/witnesses_{scale}.json')
            for group in ('Fan','CARD-A','CARD-B','CFD','MOT17'):
                grouped={f['key']:f for f in frames if f['group']==group}
                for idx,threshold in enumerate(THRESHOLDS):
                    rows=[r for r in witnesses if r['group']==group and r['threshold']==threshold]
                    codes_direct={(r['key'],r['j']):r['codes'][idx] for r in direct if r['group']==group}
                    bounds.append(bound_comparison(group,threshold,scale,rows,grouped,codes_direct))
    roots=[('MOT17',ROOT/'curator/inputs'),('TUD',ROOT/'curator/transfer'),('MOT15',HERE/'mot15_full')]
    for cohort,src in roots:
        packet=load(src/'packet.json')
        cards=load(src/'custodian.json')
        metadata=load(src/'frames.json')
        witnesses=load(external_witnesses if cohort=='MOT15' and external_witnesses else src/'witnesses.json')
        validate_cards(packet,cards)
        sample={f['key'] for f in metadata if f.get('sample')}
        seqs=sorted({f['sequence'] for f in packet['frames']})
        tests=[(s,s,False) for s in seqs]
        if cohort=='MOT15':
            tests.extend((s+'-12',s,True) for s in seqs)
        else:
            tests.append(('Pooled-'+cohort,None,False))
        for name,seq,subsample in tests:
            fs={f['key']:f for f in packet['frames'] if (seq is None or f['sequence']==seq)
                and (not subsample or f['key'] in sample)}
            source=[r for r in cards if r['key'] in fs]
            scopes.append(dict(cohort=cohort,scope=name,frames=len(fs),targets=len(source),
                               identities=len({(r['key'].split('/')[0],r['track']) for r in source})))
            for idx,t in enumerate(THRESHOLDS):
                rows=[r for r in witnesses if r['key'] in fs and r['threshold']==t]
                assert len(rows)==len(source)
                truth={(r['key'],r['j']):codes(r)[idx] for r in source}
                bounds.append(bound_comparison(name,t,100,rows,fs,truth))
                ps,rs,ss=series(name,t,rows,fs,truth)
                policies.extend(ps); runs.extend(rs); summaries.extend(ss)
    old=list(csv.DictReader((ROOT/'curator/results/sequences.csv').open(encoding='utf8')))
    primary={(r['scope'],r['threshold'],r['policy']):r for r in policies}
    random={(r['scope'],r['threshold'],r['policy']):r for r in summaries}
    for r in old:
        k=(r['scope'],r['threshold'])
        for name in ('width','file'):
            assert primary[(*k,name)]['checks']==int(r[name])
        for q in ('05','50','95'):
            assert random[(*k,'random')]['checks'+q]==int(r['random'+q])
    assert len(old)==22 and len(scopes)==17 and len(runs)==34*REPS
    dest.mkdir(parents=True,exist_ok=True)
    for name,rows in [('coupling',bounds),('policies',policies),('randomized',summaries),
                      ('replicates',runs),('scopes',scopes)]:
        write_csv(dest/(name+'.csv'),rows)
    print(len(bounds),'bound comparisons;',len(runs),'paired unrestricted and width-tie orders.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--mot15-witnesses',type=Path)
    parser.add_argument('--videos',action='store_true')
    args=parser.parse_args()
    run(args.destination,args.mot15_witnesses,args.videos)
