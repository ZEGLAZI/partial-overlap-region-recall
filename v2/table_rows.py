"""Rebuild the V2 typeset rows from the CSV records, including the saved timing runs."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
CONDITIONS=('1/2','7/10')
EXTERNAL=('ETH-Sunnyday','KITTI-13','PETS09-S2L1')
PRIMARY=('Pooled-MOT17','TUD-Campus','TUD-Stadtmitte',*EXTERNAL)
SHORT={'MOT17':'MOT17, first','Pooled-MOT17':'MOT17, second','Fan':'Potholes','CFD':'CrackForest','Pooled-TUD':'TUD, pooled'}
PACKETS={'Mixed-exact':'Mixed, exact','Mixed-hundredth':'Mixed, 0.01','Mixed-tenth':'Mixed, 0.1',
         'MOT17-hundredth':'MOT17, second','TUD-hundredth':'TUD','MOT15-hundredth':'Three MOT15 series'}

def load(name):
    with (HERE/name).open(encoding='utf8',newline='') as stream:
        return list(csv.DictReader(stream))

def indexed(rows,columns):
    index={tuple(r[s] for s in columns):r for r in rows}
    assert len(index)==len(rows)
    return index

def fmt(value):
    return str(value) if int(value)>=0 else rf'\({value}\)'

def inter(row,key):
    return rf'\([{row[key+"low"]},{row[key+"high"]}]\)'

def label(scope):
    if scope.endswith('-12'):
        return scope[:-3]+' (12)'
    return SHORT.get(scope,scope)

def budget(row):
    return row['checks']+'/'+row['openings']

def percentile(values,level):
    return sorted(values)[math.ceil(len(values)*level)-1]

def band(r):
    return '{checks50} ({checks05}--{checks95})'.format(**r)

def scores(videos=False):
    paired=indexed(load('results/coupling.csv'),('scope','threshold','scale'))
    deterministic=indexed(load('results/policies.csv'),('scope','threshold','policy'))
    simulations=indexed(load('results/randomized.csv'),('scope','threshold','policy'))
    scopes=[r['scope'] for r in load('results/scopes.csv')]
    collections=PRIMARY if videos else ['CARD-A','CARD-B','Fan','CFD','MOT17',*PRIMARY]
    answer=defaultdict(list)
    for name in collections:
        row=paired[name,'1/2','100']
        assert (row['marginal_low'], row['marginal_high'])==(row['containment_low'],row['containment_high'])
        answer['coupling'].append([label(name),row['targets'],fmt(row['gap']),inter(row,'marginal_'),
                                   inter(row,'joint_'),row['lower_gain']+'/'+row['upper_gain']])
    for name in PRIMARY:
        scores=[deterministic[name,'1/2',p] for p in ('width','file','frame')]
        unrestricted=simulations[name,'1/2','random']
        ties=simulations[name,'1/2','tied']
        answer['effort'].append([label(name),scores[0]['uncertain'],*[budget(s) for s in scores],
                                 unrestricted['checks50'],band(ties)])
    for t,suffix in zip(CONDITIONS,('50','70')):
        for name in scopes:
            scores=[deterministic[name,t,p] for p in ('width','file','frame')]
            a,b=(simulations[name,t,k] for k in ('random','tied'))
            answer['all_'+suffix].append([label(name),fmt(scores[0]['gap']),scores[0]['uncertain'],
                                          *[budget(r) for r in scores],band(a),band(b)])
        for name in EXTERNAL:
            for scope in (name,name+'-12'):
                r=paired[scope,t,'100']
                answer['external'].append([label(scope),'0.'+suffix,r['targets'],r['first'],r['second'],
                                           inter(r,'marginal_'),inter(r,'joint_')])
    return dict(answer)

def timing():
    rows=load('profile/runs.csv')+load('profile_mot15/runs.csv')
    times=defaultdict(list)
    for r in load('scaling/individual.csv'):
        times[r['packet']].append(float(r['milliseconds']))
    out=[]
    for name,description in PACKETS.items():
        runs=[r for r in rows if r['case']==name]
        assert sorted(int(r['round']) for r in runs)==list(range(6))
        assert len({r['output_sha256'] for r in runs})==1
        n=int(runs[0]['target_threshold_pairs'])
        assert len(times[name])==n and min(times[name])>=0
        valid=[r for r in runs if int(r['round'])]
        wall=[float(r['wall_seconds']) for r in valid]
        peak=max(float(r['peak_mib']) for r in valid)
        out.append([description,str(n//2),f'{median(wall):.2f}',f'{min(wall):.2f}--{max(wall):.2f}',
                    f'{peak:.1f}',f'{median(times[name]):.2f}',f'{percentile(times[name],.95):.2f}',
                    f'{percentile(times[name],.99):.2f}'])
    return out

def grid():
    repeats=defaultdict(list)
    for r in load('scaling/factorial.csv'):
        key=tuple(int(r[k]) for k in ('width','shapes','anchors','template'))
        repeats[key].append(float(r['milliseconds']))
    assert len(repeats)==324 and all(len(r)==3 for r in repeats.values())
    stats=[]
    for width in (96,192,384):
        for shapes in (4,8,12):
            row=[rf'\({width}\times {3*width//4}\)',str(shapes)]
            for a in (2,8,20):
                trials=[median(repeats[width,shapes,a,j]) for j in range(12)]
                row.append(f'{median(trials):.2f} ({max(trials):.2f})')
            stats.append(row)
    return stats

def competing_solvers():
    times=defaultdict(list)
    rows=load('milp_runs.csv')
    witnesses=json.loads((HERE/'milp_witnesses.json').read_text('utf8'))
    assert len(rows)==36*3*3
    for r in rows:
        assert int(r['mask'])==sum(1<<int(k) for k in witnesses[r['record']])
        times[(r['record'],r['solver'])].append(float(r['milliseconds']))
    assert len(times)==36*3 and all(len(x)==3 for x in times.values())
    out=[]
    for dim in ('18x13','36x24','72x48'):
        row=[r'\('+dim.replace('x',r'\times ')+r'\)']
        for alg in ('sweep','enumeration','milp'):
            cases=[median(samples) for (name,k),samples in times.items() if k==alg and name.startswith(dim)]
            assert len(cases)==12
            row.append(f'{median(cases):.2f} ({max(cases):.2f})')
        out.append(row)
    return out

def generate(dest):
    dest.mkdir(parents=True,exist_ok=True)
    all_rows=scores() | {'timing':timing(),'grid':grid(),'generic':competing_solvers()}
    for name,rows in all_rows.items():
        material=''.join(' & '.join(row)+r' \\'+'\n' for row in rows)
        (dest/(name+'.tex')).write_text(material,encoding='utf8',newline='\n')
    print(len(all_rows),'numeric fragments produced.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    generate(p.parse_args().out)
