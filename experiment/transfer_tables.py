"""Verify the frozen selectors, compare disjoint stages and audit sequence sensitivity."""
from pathlib import Path
import argparse
import collections
import json

import numpy as np

from analyse import MAIN, LABEL, Paired, csv_out, read, tex_out, ci_text
from transfer import CONTROLS, NAMES, WITHOUT_GEOMETRY

ROOT=Path(__file__).resolve().parent
ALLGROUPS=(*MAIN,'E4E68','STRESS')


def percent(x):
    return f'{x:+.2f}'.replace('-',r'\textminus{}')


def pivot(long):
    grouped={}
    for r in long:
        key=(r['key'],r['gt'])
        row=grouped.setdefault(key,{k:r[k] for k in ('group','seq','key','ts','gt')})
        name=r['method']
        if name in row:
            raise ValueError(f'Repeated prediction {key} {name}')
        row[name]=float(r['value'])
        row['bank_'+name]=float(r['ceiling'])
    return list(grouped.values())


def retain_spaced(pairs, seconds):
    keep=set()
    by_sequence=collections.defaultdict(list)
    for r in pairs:
        by_sequence[r['seq']].append((int(r['ts']),r['key']))
    for images in by_sequence.values():
        previous=None
        for stamp,key in sorted(set(images)):
            if previous is None or stamp-previous>=seconds*1_000_000:
                keep.add(key)
                previous=stamp
    return keep


def counts(rows,name,threshold):
    return sum(r[name]>=threshold for r in rows)


def paired_profile(rows,group,method,ref,test_sequences=None,threshold=.5):
    rows=[r for r in rows if r['group']==group and (test_sequences is None or r['key'] in test_sequences)]
    byseq=collections.defaultdict(list)
    for r in rows:
        byseq[r['seq']].append(r)
    gains=losses=0
    detail=[]
    for seq,obs in sorted(byseq.items()):
        a=np.array([r[method]>=threshold for r in obs])
        b=np.array([r[ref]>=threshold for r in obs])
        g=int((a & ~b).sum());l=int((b & ~a).sum())
        gains+=g;losses+=l
        detail.append(dict(group=group,seq=seq,method=method,ref=ref,n=len(obs),
                           hit_a=int(a.sum()),hit_b=int(b.sum()),gain=g,loss=l,net=g-l))
    aggregate=gains-losses
    loo=[100*(aggregate-d['net'])/(len(rows)-d['n']) for d in detail if len(rows)>d['n']]
    return dict(group=group,method=method,ref=ref,n=len(rows),sequences=len(detail),gains=gains,losses=losses,
                pp=100*aggregate/len(rows),macro_pp=np.mean([100*d['net']/d['n'] for d in detail]),
                up=sum(d['net']>0 for d in detail),tie=sum(d['net']==0 for d in detail),down=sum(d['net']<0 for d in detail),
                loo_min=min(loo) if loo else '',loo_max=max(loo) if loo else ''),detail


def tables(result,tb):
    rows=pivot(read(result/'followup_regions.csv'))
    assert len(rows)==849
    images=read(result/'followup_images.csv')
    chosen=json.loads((result/'transfer_control.json').read_text('utf8'))['baseline']
    earlier=read(result/'support_ablation_regions.csv')
    archive={(r['key'],r['gt']):r for r in earlier}
    completed={(r['key'],r['gt']):r for phase in ('b1','transfer') for r in read(result/f'{phase}_regions.csv')}
    for r in rows:
        key=(r['key'],r['gt'])
        assert r['all60']==float(completed[key]['hard45_20'])
        if r['group'] in MAIN:
            src=archive[key]
            assert all(r[a]==float(src[b]) for a,b in [('joint','intersect_greedy'),('single','intersect_single'),('mask_single','mask_single')])
    sampler=Paired(rows)
    thinned=retain_spaced(images,5)
    groups={g:[r for r in rows if r['group']==g] for g in ALLGROUPS}
    full_counts=[]; paired=[]; byseq=[]; profiles=[]
    for group,obs in groups.items():
        methods=(*CONTROLS,'joint','allocated','all60') if group in MAIN else WITHOUT_GEOMETRY
        for m in methods:
            full_counts.append(dict(group=group,method=m,n=len(obs),a50=counts(obs,m,.5),a70=counts(obs,m,.7),
                                    b50=counts(obs,'bank_'+m,.5),b70=counts(obs,'bank_'+m,.7)))
        contrasts=([('joint',ref) for ref in CONTROLS]+[('allocated','joint'),('joint','all60')]) if group in MAIN else (
                   ('rank_greedy','stereo'),('rank_single','stereo'),('stereo','all60'))
        for m,ref in dict.fromkeys(contrasts):
            for threshold in (.5,.7):
                for stage in ('','bank_'):
                    paired.append(sampler.contrast(group,stage+m,stage+ref,lambda r,column:r[column]>=threshold,threshold=threshold))
            for panel,keys in [('all',None),('spaced_5s',thinned)]:
                profile,detail=paired_profile(rows,group,m,ref,keys)
                profiles.append(dict(subset=panel,**profile))
                byseq.extend(dict(subset=panel,**line) for line in detail)
    csv_out(result/'followup_counts.csv',full_counts)
    csv_out(result/'followup_paired.csv',paired)
    csv_out(result/'followup_sequences.csv',byseq)
    csv_out(result/'followup_sensitivity.csv',profiles)
    def cnt(g,m):
        return next(v for v in full_counts if (v['group'],v['method'])==(g,m))
    def pair(g,m,ref,stage=''):
        return next(v for v in paired if (v['group'],v['method'],v['ref'],v['threshold'])==(g,stage+m,stage+ref,.5))
    def hits(g,m):
        v=cnt(g,m);return f"{v['a50']} / {v['a70']}"
    def profile(g,m,ref,sub):
        return next(v for v in profiles if (v['group'],v['method'],v['ref'],v['subset'])==(g,m,ref,sub))
    main_table=[]
    stage=[]
    acquisition_table=[]
    original=read(result/'acquisition_counts.csv')
    for m in ['stereo','mask_single','opportunity','single','direct_greedy','joint','all60']:
        if m=='opportunity':
            old=[next(x for x in original if x['group']==g and x['method']==m and x['windows']=='30') for g in MAIN]
            acquisition_table.append(['Successful-mask coverage',30,*[r['hit50']+' / '+r['hit70'] for r in old]])
        else:
            acquisition_table.append([NAMES[m],60 if m=='all60' else 30,*[hits(g,m) for g in MAIN]])
    tex_out(tb/'decision_acquisition_controls.tex',acquisition_table)
    for g in MAIN:
        early=pair(g,'joint','single','bank_');late=pair(g,'joint','single')
        s=profile(g,'joint','single','all')
        mat=np.zeros((3,3),dtype=int)
        for r in groups[g]:
            bank=int(r['bank_joint']>=.5)-int(r['bank_single']>=.5)
            final=int(r['joint']>=.5)-int(r['single']>=.5)
            mat[bank+1,final+1]+=1
        assert mat.sum()==s['n'] and mat[:,2].sum()==s['gains'] and mat[:,0].sum()==s['losses']
        for i in (-1,0,1):
            for j in (-1,0,1):
                stage.append(dict(group=g,bank_change=i,top20_change=j,n=int(mat[i+1,j+1])))
        main_table.append([LABEL[g],f"{early['b']} / {early['a']}",f"{late['b']} / {late['a']}",
                           f"{s['up']} / {s['tie']} / {s['down']}",percent(s['macro_pp']),
                           f"[{percent(s['loo_min'])}, {percent(s['loo_max'])}]"])
    csv_out(result/'followup_stages.csv',stage)
    tex_out(tb/'decision_followup.tex',main_table)
    tex_out(tb/'decision_followup_controls.tex',[[NAMES[m],*[hits(g,m) for g in MAIN]]
            for m in (*CONTROLS,'joint','allocated','all60')])
    sensitivity=[]
    for g in MAIN:
        for m,ref in dict.fromkeys([('joint','single'),('joint',chosen),('allocated','joint')]):
            a=profile(g,m,ref,'all');b=profile(g,m,ref,'spaced_5s')
            label='Same support' if ref=='single' else ('Uniform 30' if m=='allocated' else 'B1 control')
            sensitivity.append([LABEL[g],label,f"{a['up']} / {a['tie']} / {a['down']}",percent(a['macro_pp']),
                                f"[{percent(a['loo_min'])}, {percent(a['loo_max'])}]",f"{percent(b['pp'])} ({b['n']})"])
    tex_out(tb/'decision_followup_sequences.tex',sensitivity)
    budget_rows=[];budgets=[]
    for g in MAIN:
        rr=[r for r in images if r['group']==g and r['method']=='allocated']
        nr=np.array([int(r['windows']) for r in rr])
        fixed={r['key']:float(r['objective']) for r in images if r['group']==g and r['method']=='joint'}
        assert nr.sum()==30*len(rr)
        increase=100*np.mean([float(r['objective'])-fixed[r['key']] for r in rr])
        q=pair(g,'allocated','joint')
        budgets.append(dict(group=g,n_pairs=len(rr),total=int(nr.sum()),minimum=int(nr.min()),median=float(np.median(nr)),
                            maximum=int(nr.max()),less30=int((nr<30).sum()),equal30=int((nr==30).sum()),more30=int((nr>30).sum()),
                            surrogate_pp=increase))
        budget_rows.append([LABEL[g],f'{int(nr.min())} / {np.median(nr):g} / {int(nr.max())}',f'{increase:+.2f}',
                            hits(g,'joint'),hits(g,'allocated'),ci_text(q)])
    csv_out(result/'followup_allocation.csv',budgets)
    tex_out(tb/'decision_followup_allocation.tex',budget_rows)
    ext=[]
    for g in ALLGROUPS[-2:]:
        rr=groups[g]
        dominant=max(collections.Counter(r['seq'] for r in rr).items(),key=lambda x:x[1])[0]
        for held,sl in [('All',rr),('Largest sequence omitted',[r for r in rr if r['seq']!=dominant])]:
            ext.append([LABEL[g],held,len(sl),*[f"{counts(sl,m,.5)} / {counts(sl,m,.7)}" for m in WITHOUT_GEOMETRY]])
    tex_out(tb/'decision_followup_panels.tex',ext)
    print('Control',chosen)
    for row in main_table+budget_rows+ext:print(row)
    for z in sensitivity:print(z)
    print('All identities at the original 60-window readout and all earlier matched regional IoUs agree.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--tables',type=Path,default=ROOT.parent/'tables')
    o=parser.parse_args()
    tables(o.out,o.tables)
