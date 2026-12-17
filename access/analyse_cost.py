"""Summarize measured component times and compute hypothetical additional access charges."""
import collections
import csv
import json
from statistics import median
from geometry_cost import CASES,frames
from service import METHODS,BASE

NAMES={'full':'Complete scan','early':'Owner stop','uncertain':'All uncertain',
       'random':'Random','file':'File','width':'Width','frame':'Frame',
       'width16':'Width, batches of 16','delegate':'Width, sent once'}
COSTS=(0,0.1,1,5,10,25,100)
OPEN=(0,10,100,500)
RTT=(0,1,10,50)
SELECTED=('width','frame','width16','delegate')
COLS=('checks','openings','box_bytes','round_trips','app_bytes')

def load(path):
    with path.open(encoding='utf8',newline='') as h:
        for x in csv.DictReader(h):
            if int(x['round'])>0: yield x

def put(path,rows):
    with path.open('w',encoding='utf8',newline='') as h:
        w=csv.writer(h,lineterminator='\n')
        w.writerows(rows)

def tex(dest,name,rows):
    s=''.join(' & '.join(str(v) for v in x)+r'\\'+'\n' for x in rows)
    (dest/(name+'.tex')).write_text(s,encoding='utf8',newline='\n')

def charge(row,c=0,f=0,r=0):
    return row['local']+row['checks']*c+row['openings']*f+row['round_trips']*r

def cross(x,y,f=0,r=0,unit='checks'):
    # For equal overhead per operation, x costs less above this threshold.
    d=y[unit]-x[unit]
    if d<=0: return None
    return (charge(x,0,f,r)-charge(y,0,f,r))/d

def both(x,record,f=0,r=0,unit='checks'):
    values=[cross(x,record[b],f,r,unit) for b in ('full','early')]
    return None if None in values else max(values)

def number(x,dec=2):
    if x is None: return '--'
    return f'{x:.{dec}f}'

def metadata_size(ff):
    # Identifiers are frame key and implicit position. Lists are already held on each side.
    doc={'scale':100,'frames':[{k:f[k] for k in ('key','width','height','min_side','anchors','targets')}
                               for f in ff]}
    return len(json.dumps(doc,separators=(',',':'),ensure_ascii=True).encode('utf8'))

def analyse(source,dest):
    wall=collections.defaultdict(list)
    for x in load(source/'geometry.csv'):
        wall[x['scope'],x['threshold']].append(int(x['elapsed_ns']))
    by=collections.defaultdict(list)
    for x in load(source/'service.csv'):
        by[x['scope'],x['threshold'],x['method']].append(x)
    tab9=[]
    s57=[]
    s58=[]
    s59=[]
    summary=[['scope','threshold','method','runs','targets','nonempty_frames','record_json_bytes',
              *COLS,'geometry_ms','service_min_ms','service_ms','service_max_ms','local_ms',
              'c_vs_full_ms','c_vs_early_ms','c_vs_both_ms','f_vs_both_ms']]
    scenarios=[['scope','threshold','method','per_target_ms','per_open_ms','per_request_ms',
                'time_ms','time_full_ms','time_early_ms','gain_over_faster_owner_ms']]
    for s,t in CASES:
        ff=frames(s)
        n=sum(len(f['targets']) for f in ff)
        opens=sum(bool(f['targets']) for f in ff)
        stored=metadata_size(ff)
        g=median(wall[s,t])/1e6
        mt={}
        for m in METHODS:
            z=by[s,t,m]
            times=[int(x['elapsed_ns']) for x in z]
            e=median(times)/1e6
            init=0 if m in BASE else g
            mt[m]=rec={k:median(int(x[k]) for x in z) for k in COLS}
            rec.update(local=init+e,elapsed=e)
            assert m=='random' or all(len({x[k] for x in z})==1 for k in COLS)
            breaks=([None]*4 if m in BASE or m=='random' else
                    [cross(rec,mt['full']),cross(rec,mt['early']),both(rec,mt),both(rec,mt,unit='openings')])
            summary.append([s,t,m,len(z),n,opens,stored,*[f'{rec[k]:g}' for k in COLS],
                            *[number(a,6) for a in (init,min(times)/1e6,e,max(times)/1e6,init+e,*breaks)]])
            if (s,t)==CASES[0]:
                tab9.append([NAMES[m],*[f'{rec[k]:g}' for k in ('checks','openings','round_trips','app_bytes')],
                            number(e,1),number(rec['local']/1000,3)])
        label='MOT17' if s=='Pooled-MOT17' else s
        start=[label,'0.50' if t=='1/2' else '0.70']
        full,early,w,a=map(mt.get,['full','early','width','frame'])
        s57.append([*start,n,opens,number(g/1000,3),number(full['elapsed'],1),
                    int(early['checks']),int(early['openings']),number(early['elapsed'],1),
                    int(w['checks']),int(w['openings']),number(w['elapsed'],1)])
        s58.append([*start,number(cross(w,full)),number(both(w,mt)),number(both(w,mt,r=10)),
                    number(both(mt['width16'],mt,r=10)),number(both(mt['delegate'],mt,r=10)),
                    number(both(w,mt,unit='openings'),1),number(both(a,mt,unit='openings'),1)])
        for c in COSTS:
            for f in OPEN:
                for r in RTT:
                    td,te=charge(full,c,f,r),charge(early,c,f,r)
                    for m in METHODS:
                        if m in BASE: continue
                        if m=='random':
                            total=median(g+int(x['elapsed_ns'])/1e6+c*int(x['checks'])+
                                         f*int(x['openings'])+r*int(x['round_trips']) for x in by[s,t,m])
                        else: total=charge(mt[m],c,f,r)
                        scenarios.append([s,t,m,c,f,r,*[number(y,6) for y in (total,td,te,min(td,te)-total)]])
        if (s,t)==CASES[0]:
            for c,f,r in [(0,0,0),(1,0,0),(5,0,0),(10,0,0),(10,0,10),(10,0,50),(0,100,0),(0,500,0)]:
                s59.append([c,f,r,*[number(charge(mt[m],c,f,r)/1000,3)
                                    for m in ('full','early','width','frame','width16','delegate')]])
    put(dest/'summary.csv',summary)
    put(dest/'scenarios.csv',scenarios)
    for label,table in [('table9',tab9),('tableS57',s57),('tableS58',s58),('tableS59',s59)]:
        tex(dest,label,table)

