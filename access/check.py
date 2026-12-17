"""Check each recorded service transcript by replay, then rebuild the cost tables."""
import argparse
import collections
import csv
import json
from pathlib import Path
import tempfile
from geometry_cost import CASES,ROOT,HERE,frames,archived,interval,checksum,data
from replay import Target,list_order,decision,signed
from comparisons import frame_order
from service import METHODS
from analyse_cost import analyse

def readrows(path):
    with path.open(encoding='utf8',newline='') as h:
        yield from csv.DictReader(h)

def verify(source):
    if not __debug__: raise RuntimeError('Assertions must be enabled.')
    geometry=json.loads((source/'geometry.json').read_text('utf8'))
    service=json.loads((source/'service.json').read_text('utf8'))
    assert service['methods']==METHODS and list(map(tuple,service['cases']))==CASES
    assert service['random_mot17_half']>=service['measured_rounds']>=1
    assert geometry['measured_rounds']>=1 and geometry['discarded_rounds']==service['discarded_rounds']==1
    data_sets=collections.defaultdict(list)
    times=collections.defaultdict(list)
    for name,dest in [('geometry',times),('service',data_sets)]:
        for x in readrows(source/(name+'.csv')):
            assert int(x['elapsed_ns'])>0
            dest[x['scope'],x['threshold']].append(x)
        assert set(dest)==set(CASES)
    prev=ROOT/'v2/results'
    orig={(r['scope'],r['threshold'],r['policy']):r for r in readrows(prev/'policies.csv')}
    rand={(r['scope'],r['threshold'],int(r['replicate'])):
          (int(r['random']),int(r['random_open'])) for r in readrows(prev/'replicates.csv')}
    checked=runs=solutions=0
    for s,t in CASES:
        ff=frames(s)
        rows=archived(s,t)
        digest=checksum(rows)
        items=[interval(*r) for r in rows]
        assert [x.identity for x in items]==[(f['key'],j) for f in ff for j in range(len(f['targets']))]
        assert [int(x['round']) for x in times[s,t]]==list(range(geometry['measured_rounds']+1))
        for x in times[s,t]:
            assert int(x['targets'])==len(items) and x['sha256']==digest
            solutions+=1
        # Independently prepared best-overlap fractions in the source files.
        p,q=map(int,t.split('/'))
        labels={(y['key'],y['j']):sum(b*(q*y[k]['i']>=p*y[k]['u']) for b,k in [(2,'a'),(1,'b')])
                for y in data(s,'custodian.json')}
        assert all(labels[k,j] in z for k,j,z in rows)
        gap=sum(signed(labels[y.identity]) for y in items)
        assert gap==int(orig[s,t,'width']['gap'])
        limits=[Target(f['key'],j,-int(bool(f['second'])),int(bool(f['first'])))
                for f in ff if f['first']!=f['second'] for j in range(len(f['targets']))]
        checked+=len(rows)
        seen=set()
        expected={(m,k) for m in METHODS for k in range(1+(
            service['random_mot17_half'] if (s,t)==CASES[0] and m=='random' else service['measured_rounds']))}
        for x in data_sets[s,t]:
            m=x['method']
            k=int(x['round'])
            assert (m,k) in expected and (m,k) not in seen
            seen.add((m,k))
            population=limits if m=='early' else items
            if m=='full': order=items
            elif m=='early': order=limits
            elif m=='frame': order=frame_order(items)
            elif m=='random': order=list_order(items,'random',s,t,k-1)
            elif m in ('file','uncertain'): order=[y for y in items if y.width]
            else: order=sorted([y for y in items if y.width],key=lambda r:-r.width)
            lo=sum(y.low for y in population)
            hi=sum(y.high for y in population)
            n=opened=0
            previous=None
            for y in order:
                if m not in ('full','uncertain') and (m!='width16' or n%16==0):
                    if decision(lo,hi) is not None: break
                n+=1
                opened+=int(previous!=y.key)
                previous=y.key
                v=signed(labels[y.identity])
                lo+=v-y.low
                hi+=v-y.high
            assert lo<=gap<=hi and decision(lo,hi)==decision(gap,gap)
            if m in ('full','uncertain'): assert lo==hi==gap
            if m in ('full','early'): r,b=1,13
            elif m=='delegate':
                r=int(n>0)
                b=(21+10*len(order))*r
            else:
                r={'uncertain':int(n>0),'width16':(n+15)//16}.get(m,n)
                b=5*r+9*n
            cols=['checks','openings','box_bytes','round_trips','app_bytes','low','high']
            actual=tuple(int(x[c]) for c in cols)
            assert actual==(n,opened,16*n,r,b,lo,hi),(s,t,k,m,actual,(n,opened,16*n,r,b,lo,hi))
            if m in ('width','file','frame','delegate'):
                ref=orig[s,t,'width' if m=='delegate' else m]
                assert (n,opened,lo,hi)==tuple(int(ref[c]) for c in ('checks','openings','final_low','final_high'))
            if m=='random' and 1<=k<=1000: assert rand[s,t,k-1]==(n,opened)
            runs+=1
        assert seen==expected
    print(f'PASS. {checked:,} target/threshold combinations, {solutions} geometric passes, '
          f'{runs:,} service runs including warm-ups. Stops, openings, byte counts and signs agree.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'observations')
    p.add_argument('--build',type=Path,help='write recalculated tables into a new directory')
    a=p.parse_args()
    verify(a.source)
    from end_to_end import verify as check_integrated
    for name in ('integrated_concurrent.csv','integrated.csv'):
        if (a.source/name).exists():
            check_integrated(a.source,name)
    if a.build:
        a.build.mkdir(parents=True,exist_ok=False)
        analyse(a.source,a.build)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            analyse(a.source,Path(tmp))
            stored=HERE/'results'
            assert sorted(x.name for x in Path(tmp).iterdir())==sorted(x.name for x in stored.iterdir())
            for f in Path(tmp).iterdir():
                if f.read_bytes()!=(stored/f.name).read_bytes(): raise ValueError(f.name)
        print('PASS. Recomputed all access summaries, scenario grids and manuscript table rows.')

if __name__=='__main__': main()

