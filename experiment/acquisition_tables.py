"""Summarise pre-SAM window budgets, separating the designated rule and comparator diagnostics."""
from pathlib import Path
import argparse
import json

import numpy as np
from acquisition import POLICIES, BUDGETS
from analyse import MAIN, LABEL, Paired, read, csv_out, tex_out, ci_text

ROOT=Path(__file__).resolve().parent
NAMES={'geometric':'Stereo order','spatial':'Diversity of query windows','singleton':'Individual support scores',
       'singleton_nms':'Individual support scores and NMS','intersection':'Annotation-intersection coverage',
       'opportunity':'Successful-mask coverage'}


def main(result,tables):
    rows=read(result/'acquisition_b1.csv')+read(result/'acquisition_transfer.csv')
    other=read(result/'b1_regions.csv')+read(result/'transfer_regions.csv')
    original={(r['key'],r['gt']):float(r['hard45_20']) for r in other}
    assert len(rows)==741
    for r in rows:
        assert all(float(r[m+'_60'])==original[r['key'],r['gt']] for m in POLICIES)
    paired=Paired(rows)
    baseline=json.loads((result/'acquisition_control.json').read_text(encoding='utf8'))['baseline']
    total=[]; pairs=[]
    for group in (*MAIN,'POOL'):
        part=paired.groups[group][0]
        for cap in BUDGETS:
            for m in POLICIES:
                prefix=m+'_'+str(cap)
                total.append(dict(group=group,k=20,windows=cap,prompts=cap*5,masks=cap*15,method=m,n=len(part),
                                  hit50=sum(float(r[prefix])>=.5 for r in part),hit70=sum(float(r[prefix])>=.7 for r in part),
                                  available50=sum(float(r['bank_'+prefix])>=.5 for r in part),
                                  available70=sum(float(r['bank_'+prefix])>=.7 for r in part)))
            for threshold in (50,70):
                def positive(r,field):return float(r[field])>=threshold/100
                for m in ('opportunity','intersection'):
                    for ref,cap2 in [(baseline,cap),('geometric',cap),('geometric',60)]+([('intersection',cap)] if m=='opportunity' else []):
                        if ref=='geometric' and cap==60 and cap2==cap:
                            continue
                        pairs.append(paired.contrast(group,f'{m}_{cap}',f'{ref}_{cap2}',positive,
                                                     windows=cap,threshold=threshold))
    def pair(g,m,ref,t=50):
        return next(v for v in pairs if v['group']==g and v['windows']==30 and v['threshold']==t and
                    v['method']==m+'_30' and v['ref']==ref)
    def row(g,m,cap):
        return next(x for x in total if (x['group'],x['method'],x['windows'])==(g,m,cap))
    def both(g,m,cap):
        x=row(g,m,cap)
        return str(x['hit50'])+' / '+str(x['hit70'])
    top=[[NAMES[m],30,*[both(g,m,30) for g in MAIN]] for m in POLICIES]
    top.append(['All geometric windows',60,*[both(g,'geometric',60) for g in MAIN]])
    tex_out(tables/'decision_generation.tex',top)
    budget=[]
    for g in MAIN:
        for m in POLICIES:
            budget.append([LABEL[g],NAMES[m],*[both(g,m,cap) for cap in BUDGETS]])
    tex_out(tables/'decision_generation_budgets.tex',budget)
    diag=[]
    for g in MAIN:
        for m in ('opportunity','intersection'):
            v=pair(g,m,baseline+'_30');v2=pair(g,m,'geometric_30')
            diag.append([LABEL[g],NAMES[m],v['gains'],v['losses'],ci_text(v),ci_text(v2)])
    tex_out(tables/'decision_generation_paired.tex',diag)
    csv_out(result/'acquisition_counts.csv',total)
    csv_out(result/'acquisition_paired.csv',pairs)
    for g in MAIN:
        for m in ('opportunity','intersection'):
            for ref in (baseline+'_30','geometric_30','geometric_60'):
                v=pair(g,m,ref)
                print(g,m,ref,v['gains'],v['losses'],ci_text(v))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    o=p.parse_args()
    main(o.out,o.tables)
