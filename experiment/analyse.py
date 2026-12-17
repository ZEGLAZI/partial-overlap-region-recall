"""Verify region identities and the published control, then tabulate paired differences."""
from pathlib import Path
import argparse
import csv
import json

import numpy as np

ROOT=Path(__file__).resolve().parent
MAIN=('B1','B23','ITALY')
PANELS=(*MAIN,'E4E68','STRESS')
LABEL=dict(zip((*PANELS,'POOL'),('Germany B1','Germany B2--B3','Italy','Panel A','Panel B','Pooled')))
STANDARD=['hard30','hard45','hard60','hard70','hard90','soft_linear','soft_gaussian']
METHODS=[*STANDARD,'target_prior','transport','mixture','singleton_nms','undivided','guard']
NAMES={'hard30':'Hard NMS, 0.30','hard45':'Hard NMS, 0.45 (B1 choice)','hard60':'Hard NMS, 0.60',
       'hard70':'Hard NMS, 0.70','hard90':'Hard NMS, 0.90','soft_linear':'Linear Soft-NMS',
       'soft_gaussian':'Gaussian Soft-NMS','target_prior':'B1 annotations, greedy coverage',
       'transport':'Transported annotations only','mixture':'B1 and transported annotations',
       'singleton_nms':'Same mixture, singleton scores and NMS','undivided':'Same mixture, undivided votes',
       'guard':'Size-restricted selection'}


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def csv_out(path,rows):
    with path.open('w',encoding='utf8',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0].keys());out.writeheader();out.writerows(rows)


def tex_out(path, rows):
    path.write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows),encoding='utf8')


def ci_text(row):
    def fmt(x):
        return f'{x:+.2f}'.replace('-',r'\textminus{}')
    return f"{fmt(row['pp'])} [{fmt(row['lo'])}, {fmt(row['hi'])}]"


class Paired:
    def __init__(self, rows):
        self.groups={}
        for panel in [*PANELS,'POOL']:
            rr=[r for r in rows if r['group']==panel or (panel=='POOL' and r['group'] in MAIN)]
            if not rr:
                continue
            rng=np.random.default_rng(12122026)
            matrix=[]
            names=[]
            for g in dict.fromkeys(r['group'] for r in rr):
                seq=sorted({r['seq'] for r in rr if r['group']==g})
                n=len(seq)
                matrix.append(rng.multinomial(n, np.full(n,1/n), size=20000).astype(float))
                names.extend((g,s) for s in seq)
            inverse=np.array([names.index((r['group'],r['seq'])) for r in rr])
            weight=np.column_stack(matrix)
            self.groups[panel]=(rr,inverse,weight,weight@np.bincount(inverse))

    def contrast(self,panel,method,ref,test,**meta):
        rows,inv,weight,denom=self.groups[panel]
        a=np.array([test(r,method) for r in rows],dtype=bool)
        b=np.array([test(r,ref) for r in rows],dtype=bool)
        d=a.astype(int)-b.astype(int)
        group=np.bincount(inv,weights=d)
        lo,hi=np.percentile(100*(weight@group)/denom,[2.5,97.5])
        return dict(**meta,group=panel,method=method,ref=ref,n=len(a),a=int(a.sum()),b=int(b.sum()),
                    gains=int((d>0).sum()),losses=int((d<0).sum()),pp=100*d.mean(),lo=lo,hi=hi,
                    seq_up=int((group>0).sum()),seq_tie=int((group==0).sum()),seq_down=int((group<0).sum()))


def build(root, table_dir):
    hist=read(root/'historical_region_hits.csv')
    observed=read(root/'b1_regions.csv')+read(root/'transfer_regions.csv')
    protected={(r['key'],r['gt']):r for r in read(ROOT.parent/'data/protected_regions.csv')}
    assert len(hist)==741 and len(observed)==len(protected)==849
    for r in observed:
        o=protected[r['key'],r['gt']]
        assert abs(float(o['free70'])-float(r['hard70_20']))<1e-12
        r['guard_20']=o['guard']
    control=json.loads((root/'control.json').read_text(encoding='utf8'))['baseline']
    hstat=Paired(hist); pstat=Paired(observed)
    hc=[];sc=[];summary=[]; oracle_summary=[]
    contrasts=[('s31_r31','s22_r22'),('s31_rgeo','s22_rgeo'),('s31_r22','s22_r22'),
               ('s31_r31','s31_r22'),('s22_r31','s22_r22'),('s31_r31','s22_r31')]
    for g in (*MAIN,'POOL'):
        for cap in (5,10,20,50,60):
            for threshold in (50,70):
                def membership(r,m):
                    return bool(int(r[f'{m}_k{cap}_t{threshold}']))
                hc.extend(hstat.contrast(g,m,c,membership,k=cap,threshold=threshold) for m,c in contrasts)
    def hist_contrast(g,m,c,cap=20,th=50):
        return next(v for v in hc if (v['group'],v['method'],v['ref'],v['k'],v['threshold'])==(g,m,c,cap,th))
    crossed=[]
    for g in (*MAIN,'POOL'):
        r=hist_contrast(g,'s31_r31','s22_r22')
        crossed.append([LABEL[g],r['b'],hist_contrast(g,'s31_r22','s22_r22')['a'],
                        hist_contrast(g,'s22_r31','s22_r22')['a'],r['a'],ci_text(r)])
    tex_out(table_dir/'decision_crossed.tex',crossed)
    local=[]
    for g in (*MAIN,'POOL'):
        c=hist_contrast(g,'s31_rgeo','s22_rgeo')
        q=hist_contrast(g,'s31_r31','s22_r22')
        local.append([LABEL[g],c['gains'],c['losses'],ci_text(c),q['gains'],q['losses']])
    tex_out(table_dir/'decision_local.tex',local)

    for g in PANELS:
        rows=pstat.groups[g][0]
        for cap in (5,10,20):
            def hit(r,m):
                return float(r[f'{m}_{cap}'])>=threshold/100
            for m in METHODS:
                if m=='guard' and cap!=20:
                    continue
                summary.append(dict(group=g,method=m,k=cap,n=len(rows),
                                    hit50=sum(float(r[f'{m}_{cap}'])>=.50 for r in rows),
                                    hit70=sum(float(r[f'{m}_{cap}'])>=.70 for r in rows)))
            for threshold in (50,70):
                for ref in [control,'soft_linear','soft_gaussian','target_prior','transport','singleton_nms','undivided']+(['guard'] if cap==20 else []):
                    sc.append(pstat.contrast(g,'mixture',ref,hit,k=cap,threshold=threshold))
    def counts(m,g):
        x=next(v for v in summary if (v['method'],v['group'],v['k'])==(m,g,20))
        return f"{x['hit50']} / {x['hit70']}"
    tex_out(table_dir/'decision_set.tex',[[NAMES[m],*[counts(m,g) for g in PANELS]]
            for m in [control,'soft_linear','target_prior','transport','mixture','singleton_nms','guard']])
    tex_out(table_dir/'decision_controls.tex',[[NAMES[m],*[counts(m,g) for g in PANELS]] for m in METHODS])
    def set_contrast(g,ref):
        return next(v for v in sc if (v['group'],v['ref'],v['k'],v['threshold'])==(g,ref,20,50))
    checks=[]
    for g in PANELS:
        for ref in [control,'target_prior']:
            v=set_contrast(g,ref)
            checks.append([LABEL[g],('Hard NMS, 0.45' if ref==control else 'B1 annotations only'),
                           v['gains'],v['losses'],ci_text(v)])
    tex_out(table_dir/'decision_paired.tex',checks)
    oracle=read(root/'oracle_witnesses.csv')
    for g in (*MAIN,'POOL'):
        hr=hstat.groups[g][0]
        for cap in (5,10,20):
            for th in [50,70]:
                rr=[r for r in oracle if (r['group']==g or g=='POOL') and int(r['k'])==cap and float(r['threshold'])==th/100]
                tot={m:sum(int(r['hits']) for r in rr if r['policy']==m) for m in ('any','best_local','true_iou_order')}
                bank=sum(int(r[f'bank_{th}']) for r in hr)
                own=sum(int(r['bank']) for r in rr if r['policy']=='any')
                assert bank==own
                oracle_summary.append(dict(group=g,k=cap,threshold=th,n=len(hr),bank=bank,**tot,
                                           retained31=sum(int(r[f's31_r31_k60_t{th}']) for r in hr),
                                           output31=sum(int(r[f's31_r31_k{cap}_t{th}']) for r in hr)))
    cols=['bank','any','best_local','true_iou_order','retained31','output31']
    tex_out(table_dir/'decision_ceiling.tex',[[LABEL[g],*[v[c] for c in cols]] for g in (*MAIN,'POOL')
            for v in oracle_summary if (v['group'],v['k'],v['threshold'])==(g,20,50)])
    tex_out(table_dir/'decision_ceiling_budgets.tex',[[v['k'],f"{v['threshold']/100:.2f}",*[v[c] for c in cols]]
            for v in oracle_summary if v['group']=='POOL'])
    csv_out(root/'descriptor_paired.csv',hc)
    csv_out(root/'set_paired.csv',sc)
    csv_out(root/'set_counts.csv',summary)
    csv_out(root/'oracle_counts.csv',oracle_summary)
    print('Matched the historical 0.70 suppression outcome for all 849 regions.')
    for g in (*MAIN,'POOL'):
        print('Descriptors',g,hist_contrast(g,'s31_r31','s22_r22'))
    for g in PANELS:
        print('Set',g,set_contrast(g,control))
    for g in (*MAIN,'POOL'):
        print('Ceilings',next(v for v in oracle_summary if (v['group'],v['k'],v['threshold'])==(g,20,50)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    opt=p.parse_args()
    build(opt.out,opt.tables)
