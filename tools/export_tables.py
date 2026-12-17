"""Write the calculated rows in reading order as CSV. Table 2 has two panels."""
import csv
from pathlib import Path
import sys
import re
import hashlib
import json

root = Path(__file__).resolve().parents[1]
folder = root/'report'
headers = {
 '01':'panel pairs regions sequences',
 '02a':'population iou regions separate_hit_miss pixel_hit_miss rectangle_hit_miss',
 '02b':'anchors forced_hits forced_misses decided unique multiple',
 '03':'list anchors regions forced_hits forced_misses open hit_range direct',
 '04':'iou order first_strict_prefix bounds_7 bounds_20 direct',
 '05':'dataset iou regions direct exact rounded_001 rounded_01',
 '06':'population regions gap separate common lower_upper_changes',
 '07':'population uncertain width_checks_openings file_checks_openings frame_checks_openings random width_shuffled',
 '08':'packet regions median_s range_s peak_mib p50_ms p95_ms p99_ms',
 '09':'operation checks openings requests bytes exchange_ms total_s',
 '10':'sequence occurrences AB_marginal AB_common AC_marginal AC_common prior fresh A D2 Dt D',
 'S1':'population regions both only60 only30 intersection direct',
 'S2':'series regions single_050 single_070 omitted_050 omitted_070',
 'S3':'population hits separate common width file frame',
 'S4':'population occurrences endpoint_pairs marginal_pp common_pp observed_pp checks_marginal_common',
 'S5':'population iou scan_s early_s width_s crossover_scan_ms crossover_early_ms',
 'S6':'sequence AB_bounds AB_observed AC_bounds AC_observed',
 'S7':'population occurrences prior difference fresh A D2 Dt D',
 'S8':'population fixed median p05 p95 strict'
}
counts = {}


def csvdata_raw(path):
    with (root/path).open(encoding='utf8',newline='') as f:
        return list(csv.reader(f))


def csvdata(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def record(source, **conditions):
    row,=[r for r in source if all(r[k]==str(v) for k,v in conditions.items())]
    return row


def emit(key,rows):
    cols = headers[key].split()
    output = folder/f'table_{key}.csv'
    assert len(rows)>0 and all(len(r)==len(cols) for r in rows),key
    with output.open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(cols)
        writer.writerows(rows)
    counts[key]=len(rows)


def check(number,rows):
    emit('10' if number==10 else f'S{number}',rows)


folder.mkdir(exist_ok=True)
videos='--videos' in sys.argv
if not videos:
    pairs=csvdata('experiment/inputs/pairs')
    cohorts=[]
    for panel in dict.fromkeys(r['panel'] for r in pairs):
        p=[r for r in pairs if r['panel']==panel]
        cohorts.append([panel,len(p),sum(int(r['regions']) for r in p),len({r['sequence'] for r in p})])
    emit('01',cohorts)
    sources = {
        '02a':'tables/decision_joint_cells', '02b':'tables/decision_anchor_main',
        '03':'tables/decision_other_readouts','04':'tables/decision_ranking_sensitivity',
        '05':'tables/decision_precision_main','06':'v2/tables/coupling','07':'v2/tables/effort',
        '08':'v2/tables/timing','09':'access/results/table9'
    }
    for key,path in sources.items():
        material=(root/(path+'.tex')).read_text(encoding='utf8')
        data=[]
        for line in material.splitlines():
            if '&' in line:
                line=line.replace(r'\(','').replace(r'\)','').rstrip().removesuffix(r'\\')
                data.append([c.strip() for c in line.split('&')])
        emit(key,data)


def total(rows):
    return ['Total']+[sum(map(int,col)) for col in zip(*(r[1:] for r in rows))]
def gap(a,b):
    return f'[{a},{b}]'
def name(g):
    return {'MOT17 first':'MOT17, first','MOT17 second':'MOT17, second','Pooled-MOT17':'MOT17, second'}.get(g,g)
obs=csvdata('reuse/output/results')
runs=csvdata('reuse/output/history')
ties=csvdata('reuse/output/ties')
past=csvdata('reuse/output/old_ties')
main,obsrows=[],[]
for t in ties:
    g=t['sequence']
    a,b=[record(obs,sequence=g,list=l,metric='avg') for l in ('B1','B2')]
    h=record(runs,sequence=g,earlier=1,stage='checked')
    assert h['joint_checks']==t['joint_fixed'] and h['pair_checks']==t['pair_fixed']
    assert int(t['joint_fixed'])<int(t['bridge_fixed']) and int(t['bridge_wins'])==1000
    assert b['direct']==t['actual'] and a['N']==b['N']==h['N']==t['N']
    main.append([g,a['N'],a['marg_matched'],a['common_matched'],b['marg_matched'],b['common_matched'],h['retained'],h['fresh_checks'],h['A_checks'],h['pair_checks'],t['bridge_fixed'],t['joint_fixed']])
    obsrows.append([g,gap(a['common_L'],a['common_U']),a['direct'],gap(b['common_L'],b['common_U']),b['direct']])
final=total(main)
assert final[1:]==[31261,13231,12551,10900,9683,12016,9344,4879,3517,3385,3117]
check(10,main+[final])
if not videos:
    pop=csvdata('experiment/results/response_counts')
    arr=[]
    for k,g in zip(['B1','B23','ITALY','E4E68','STRESS'],['Germany B1','Germany B2--B3','Italy','CARD-A','CARD-B']):
        a,b=[record(pop,group=k,method=m,threshold=0.5) for m in ['joint','direct']]
        arr.append([g,a['regions'],a['common'],a['full_only'],a['reduced_only'],a['hits'],b['hits']])
    check(1,arr+[total(arr)])
    seq=csvdata('experiment/results/precision_sequences')
    loo=csvdata('experiment/results/precision_leave_one')
    arr=[]
    for j in range(1,4):
        both=[record(q,group='Fan',threshold=t,scale=100,**{k:f'dataset{j}'}) for q,k in [(seq,'sequence'),(loo,'omitted')] for t in ('1/2','7/10')]
        arr.append([j,both[0]['n']]+[gap(r['low'],r['high']) for r in both])
    check(2,arr)
scopes=['Pooled-MOT17','TUD-Campus','TUD-Stadtmitte','ETH-Sunnyday','KITTI-13','PETS09-S2L1']
cc=csvdata('v2/results/coupling')
pp=csvdata('v2/results/policies')
arr=[]
for g in scopes:
    d=record(cc,scope=g,threshold='7/10',scale=100)
    arr.append([name(g),d['first']+'/'+d['second'],gap(d['marginal_low'],d['marginal_high']),gap(d['joint_low'],d['joint_high'])]+[record(pp,scope=g,threshold='7/10',policy=q)['checks'] for q in ['width','file','frame']])
check(3,arr)
if not videos:
    av=csvdata('average/results/intervals')
    cost=csvdata('average/results/checks')
    arr=[]
    for r in av:
        g=r['population']
        if g.startswith('Three'):
            continue
        def pct(k):
            return f"{10*int(r[k])/int(r['targets']):.2f}"
        pair='/'.join(record(cost,population=g,order='width',method=q)['checks'] for q in ['marginal','common'])
        arr.append([name(g),r['targets'],r['endpoint_pairs'],gap(pct('marginal_low'),pct('marginal_high')),gap(pct('common_low'),pct('common_high')),pct('observed'),pair])
    check(4,arr)
    acc=csvdata('access/results/summary')
    arr=[]
    for g in scopes:
        for t,v in [('1/2','0.50'),('7/10','0.70')]:
            rr=[record(acc,scope=g,threshold=t,method=m) for m in ['full','early','width']]
            arr.append([name(g),v]+[f"{float(r['local_ms'])/1000:.3f}" for r in rr]+[f"{float(rr[2][k]):.2f}" for k in ['c_vs_full_ms','c_vs_early_ms']])
    check(5,arr)
check(6,obsrows)
arr=[]
old=csvdata('reuse/output/archive')
for r in past:
    h=record(old,sequence=r['sequence'],earlier=1,stage='checked')
    arr.append([name(r['sequence']),h['N'],h['retained'],r['actual'],h['fresh_checks'],h['A_checks'],h['pair_checks'],r['bridge_fixed'],r['joint_fixed']])
prev=total(arr)
prev[3]='--'
check(7,arr+[prev])
check(8,[[name(r['sequence']),int(r['bridge_fixed'])-int(r['joint_fixed']),int(float(r['bridge_diff_median'])),r['bridge_diff05'],r['bridge_diff95'],r['bridge_wins']] for r in ties+past])
if videos:
    emit('07',[[v.strip().replace(r'\(','').replace(r'\)','') for v in row] for row in
               csvdata_raw('v2/results/effort.csv')])
    assert set(counts)=={'07','10','S3','S6','S7','S8'}
else:
    assert set(headers)==set(counts) and sum(counts.values())==137
files=sorted(folder.glob('table_*.csv'))
checks={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
expected=json.loads((root/'rows-sha256.json').read_text(encoding='ascii'))
if videos:
    expected={f'table_{key}.csv':expected[f'table_{key}.csv'] for key in counts}
if checks != expected:
    raise ValueError('Check the exported rows: '+str([k for k in set(expected)|set(checks) if expected.get(k)!=checks.get(k)]))
if videos:
    print('PASS. Verified',sum(counts.values()),'rows in Tables 7, 10, S3 and S6 to S8.')
else:
    print('PASS. Verified 137 data rows across 18 tables. Table 2 has two panels.')
print(f'Checks saved across six videos: {final[-2]-final[-1]} / {final[-2]} = {100*(1-final[-1]/final[-2]):.2f}%')
