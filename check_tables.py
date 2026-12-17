"""Rebuild the manuscript's numeric table rows and check their archived inputs.
Run from any directory with Python 3.10+ and NumPy. Use --write to regenerate.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
GROUPS = ('B1_GROUPED_OOF','B2_B3_DEVELOPMENT','ITALY_TRANSFER')
SHORTS = ('B1','B23','ITALY')
PANELS = (*SHORTS,'E4E68','STRESS')
LABEL = dict(zip(PANELS,('Germany B1','Germany B2--B3','Italy','Additional panel A','Additional panel B')))
VARIANTS = ('tail_replay','independent','conditional')
PRIORITY = 'Learned localization-quality ranking'
NATIVE = 'Native confidence of retained mask'
TICKS = np.arange(50,100,5) / 100


def expect(test, description):
    if not test:
        raise ValueError(description)


def read(name):
    with (DATA / (name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def only(items, **criteria):
    matches=[r for r in items if all(r.get(key)==str(value) for key,value in criteria.items())]
    expect(len(matches)==1, f'Expected one {criteria}, found {len(matches)}')
    return matches[0]


def index(rows, *columns):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in columns)].append(r)
    return groups


def pct(n, denom):
    return f'{100*n/denom:.2f}'


def summary(values):
    values=np.asarray(values,dtype=float)
    mask=values[:,None]>=TICKS
    return int(mask[:,0].sum()),int(mask[:,4].sum()),100*float(mask.mean())


def close(a,b,tol=0.000006):
    return math.isclose(float(a),float(b),rel_tol=0,abs_tol=tol)


def uncertainty(row):
    return f"{float(row['delta_pp']):+.2f} [{float(row['lo']):.2f}, {float(row['hi']):.2f}]".replace('-',r'\textminus{}')


def classifications(pred, reference):
    a,b=np.asarray(pred,dtype=bool),np.asarray(reference,dtype=bool)
    return int(np.sum(a&~b)),int(np.sum(~a&b))


def table_results():
    tables={}
    frames=read('pairs')
    totals=[(178,247,20),(258,285,34),(177,209,30),(68,81,5),(28,27,6)]
    roles=['Grouped out-of-fold predictions','Development, model fitted on B1','Transfer, previously examined',
           'Exploratory sequence check','Additional sequence check']
    tables['cohorts']=[]
    for group,limits,role in zip(PANELS,totals,roles):
        selected=[x for x in frames if x['panel']==group]
        observed=(len(selected),sum(int(x['regions']) for x in selected),len({x['sequence'] for x in selected}))
        expect(observed==limits, group+' sampling counts')
        tables['cohorts'].append([LABEL[group],*observed,role])
    expect(len({x['key'] for x in frames})==709 and sum(int(x['regions'])==0 for x in frames)==1,'Frame keys and empty pair')

    ranking=index(read('ranking_by_region'),'cohort','method','K')
    archived=read('ranking_summary')
    for row in archived:
        a=ranking[row['cohort'],row['method'],row['K']]
        expect(len({(v['image_id'],v['gt_index']) for v in a})==len(a)==int(row['n_gt']),'Ranking denominators')
        for thresh in (50,70):
            n=sum(float(v['best_iou'])>=thresh/100 for v in a)
            expect(n==int(row['hits'+str(thresh)])==sum(int(v['hit'+str(thresh)]) for v in a),'Ranking region counts')
    principal=[('Geometric prompt, native choice, geometric order','Geometric-prompt SAM reference'),
               ('Native choice over 15 masks, native order','Native mask selection and native ranking'),
               ('Learned choice, geometric order','Stereo-geometric order'),
               ('Learned choice, native score of retained mask',NATIVE),
               ('Learned choice, maximum native score in window','Maximum native hypothesis confidence'),
               ('Learned choice, learned score',PRIORITY)]
    tables['ranking']=[]
    for label,method in principal:
        line=[label]
        for group in GROUPS:
            a=only(archived,cohort=group,method=method,K=20)
            line.append(a['hits50']+' / '+a['hits70'])
        tables['ranking'].append(line)

    paired=read('ranking_paired')
    tables['ranking_pairs']=[]
    for comp,name in [(NATIVE,'Native score of retained mask'),('Maximum native hypothesis confidence','Maximum native score in window'),('Stereo-geometric order','Geometric order')]:
        line=[name]
        for g in GROUPS:
            row=only(paired,cohort=g,comparison=PRIORITY+' minus '+comp,K=20,threshold='0.5')
            def by_id(m):return {(x['image_id'],x['gt_index']):float(x['best_iou'])>=.5 for x in ranking[g,m,'20']}
            a,b=by_id(PRIORITY),by_id(comp)
            expect(a.keys()==b.keys(),'Paired region IDs')
            gained,lost=classifications([a[k] for k in a],[b[k] for k in a])
            expect((gained,lost)==(int(row['gained']),int(row['lost'])) and close(100*(gained-lost)/len(a),row['delta_pp']),'Paired ranking')
            line.append(f"{float(row['delta_pp']):+.2f} [{float(row['ci_low_pp']):.2f}, {float(row['ci_high_pp']):.2f}]".replace('-',r'\textminus{}'))
        tables['ranking_pairs'].append(line)
    drows=index(read('descriptor_by_region'),'cohort','method','K')
    dsummary=read('descriptor_summary')
    tables['descriptors']=[]
    for method,desc in [('GEOM3_NATIVE','Native score at the geometric prompt'),('BANK15_NATIVE','Native score over 15 masks'),
            ('BANK15_MEDOID50','Bank medoid'),('LEARNED_SAM','Confidence and prompt identity (13)'),
            ('LEARNED_NO_AGREEMENT','Add relative geometry and shape (22)'),('LEARNED_SHAPE','Add within-window agreement (31)'),
            ('LEARNED_FULL','Add further context descriptors (38)')]:
        line=[desc]
        for g in GROUPS:
            vals=drows[g,method,'20'];n=sum(float(x['best_iou'])>=.5 for x in vals)
            expect(close(n/len(vals),only(dsummary,cohort=g,method=method,K=20,iou='0.5')['recall']),'Descriptor ablation')
            line.append(pct(n,len(vals)))
        tables['descriptors'].append(line)

    crossed=read('crossed_scores')
    tables['crossed']=[]
    for n in ('13','22','31','38'):
        x=only(crossed,group='ALL',selector=n)
        fields=['order_'+v for v in ('13','22','31','38')]
        for v in fields:expect(int(x[v])==sum(int(only(crossed,group=g,selector=n)[v]) for g in GROUPS),'Crossed pooled panel')
        tables['crossed'].append([n,*[x[v] for v in fields]])
    pts=read('point_selection')
    tables['prompts']=[]
    for n,lab in [('random','Original draws'),('spatial','Spatial placement'),('adaptive','Mask-conditioned placement')]:
        x=only(pts,cohort='ALL',method=n)
        line=[lab,x['available'],x['retained']]
        for g in GROUPS:line.append(only(pts,cohort=g,method=n)['r20'])
        expect(sum(map(int,line[-3:]))==int(x['r20']),'Prompt selection totals')
        tables['prompts'].append([*line,x['r20']])
    late=read('late_selection')
    tables['suppression']=[]
    for name,label in [('post_hard90','Select locally, then suppress'),('joint_hard90','Deferred choice, one per window'),('free_hard90','Unrestricted suppression')]:
        line=[label]
        for group in ('E4E68','STRESS'):
            row=only(late,panel=group,method=name)
            line.append(row['IoU50']+' / '+row['IoU70'])
        tables['suppression'].append(line)

    refined=index(read('original_and_refined_regions'),'group','policy')
    published=read('refinement_summary')
    for row in published:
        rr=refined[row['group'],row['policy']]
        n50,n70,mean=summary([float(x[row['method']]) for x in rr])
        expect((len(rr),n50,n70)==tuple(int(row[k]) for k in ('n','hit50','hit70')) and close(mean,row['mean_recall']),'Refinement counts')
    tables['calibration']=[]
    for group in PANELS:
        vals=refined[group,'joint_hard90']
        data=[summary([float(x[m]) for x in vals]) for m in ['E9','E10','fixed']]
        tables['calibration'].append([LABEL[group],len(vals),*[v[0] for v in data],*[v[1] for v in data]])
    tables['profiles']=[]
    for name,label in [('E9','Raw boxes'),('E10','Affine edges'),('fixed','Fixed margins'),('shape','Geometry only'),
        ('left','Geometry and left-image profiles'),('support','Left-image model and disparity availability'),
        ('shifted','Shifted disparity'),('E11','Aligned disparity')]:
        x=only(published,group='ITALY',policy='joint_hard90',method=name)
        tables['profiles'].append([label,x['hit50'],x['hit70'],f"{float(x['mean_recall']):.2f}"])

    protected=index(read('protected_regions'),'group')
    pc=read('protected_summary')
    for row in pc:
        rr=protected[(row['group'],)]
        m=row['method'];a,b,mean=summary([float(x[m]) for x in rr])
        expect((a,b)==(int(row['hit50']),int(row['hit70'])) and close(mean,row['mean_recall']),'Protected ranking counts')
    all_fixed=read('protected_regions')
    expect(len(all_fixed)==849 and all(x['guard']==x['simple'] for x in all_fixed),'Historical restricted score equality')
    tables['protected']=[]
    for name,label in [('free70','Ordinary suppression at 0.70'),('plain_B1','Ordinary suppression at 0.45, chosen on B1'),
         ('product_all','Spatial weighting at all heights'),('guard','Restricted substitutions'),('simple','Direct selection of small boxes'),
         ('exact','Exact maximisation of the priority sum'),('heuristic','Restricted rule with manually set centre and scales')]:
        x=only(pc,group='ITALY',method=name)
        tables['protected'].append([label,x['hit50'],x['hit70'],f"{float(x['mean_recall']):.2f}"])

    window_rows=read('window_regions')
    sw=read('window_summary')
    def in_part(row,part):
        h=int(row['height'])
        return part=='all' or (part=='small' and h<32) or (part=='medium' and 32<=h<64) or (part=='large' and h>=64)
    def cases(g,p):return [r for r in window_rows if r['group']==g and in_part(r,p)]
    for row in sw:
        vals=cases(row['group'],row['subset'])
        a,b,mean=summary([float(v[row['method']]) for v in vals])
        expect((len(vals),a,b)==tuple(int(row[k]) for k in ['n','hit50','hit70']) and close(mean,row['mean_recall']),'Window counts')
    tables['windows']=[]
    for group in ('ITALY','B23'):
        for part in ('small','medium','large','all'):
            line=[LABEL[group],part.title(),len(cases(group,part))]
            for v in VARIANTS:
                r=only(sw,group=group,subset=part,method=v+'_guard')
                line.append(r['hit50']+' / '+r['hit70'])
            tables['windows'].append(line)
    placement_pairs=read('window_paired')
    tables['placement_pairs']=[]
    for group in ('ITALY','B23'):
        vals=cases(group,'small')
        sequences,inv=np.unique([x['seq'] for x in vals],return_inverse=True)
        weights=np.random.default_rng(12122026).multinomial(len(sequences),np.full(len(sequences),1/len(sequences)),size=20000)
        for method,control,label in [(VARIANTS[2],VARIANTS[0],'Conditional vs replay'),(VARIANTS[2],VARIANTS[1],'Conditional vs fixed'),(VARIANTS[1],VARIANTS[0],'Fixed vs replay')]:
            a=np.asarray([float(x[method+'_guard'])>=.5 for x in vals])
            b=np.asarray([float(x[control+'_guard'])>=.5 for x in vals])
            gain,loss=classifications(a,b)
            row=only(placement_pairs,group=group,subset='small',cut='0.5',method=method+'_guard',reference=control+'_guard')
            num=np.bincount(inv,weights=a.astype(int)-b.astype(int))
            den=np.bincount(inv)
            lo,hi=np.percentile(100*(weights@num)/(weights@den),[2.5,97.5])
            expect(gain==int(row['gain']) and loss==int(row['loss']) and close(row['lo'],lo) and close(row['hi'],hi)
                  and close(row['delta_pp'],100*(gain-loss)/len(vals)),'Window paired interval')
            tables['placement_pairs'].append([LABEL[group],label,gain,loss,uncertainty(row)])
    gaps=read('window_points')
    tables['uncovered']=[]
    for group in ('ITALY','B23'):
        vals=[r for r in gaps if r['group']==group and int(r['height'])<32 and r['original_window']=='0']
        for v,label in [('independent','Fixed'),('conditional','Conditional')]:
            tables['uncovered'].append([LABEL[group],label,len(vals),sum(int(x[v+'_tail5']) for x in vals),
                sum(float(x[v+'_full'])>=.5 for x in vals),sum(float(x[v+'_final'])>=.5 for x in vals)])

    selection=read('window_selection');replay=read('window_replay')
    expect(len(selection)==435*3 and all(r['same_set']=='1' for r in selection),'Simplified selection on new windows')
    expect(sum(int(x['boxes_changed']) for x in replay)==2 and len(replay)*180==78300,'Replay drift')
    expect(all(float(r['archive_'+k])==float(r['tail_replay_'+k]) for r in window_rows for k in ('full','free','guard')),'Replay parity')
    for group in SHORTS:
        ref=only(published,group=group,policy='free_hard70',method='fixed')
        prior=only(pc,group=group,method='free70')
        expect(ref['hit50']==prior['hit50'] and ref['hit70']==prior['hit70'],'Bridge between experiments')
    return tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    write=parser.parse_args().write
    tables=table_results()
    for name,rows in tables.items():
        path=HERE/'tables'/(name+'.tex')
        text=''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in rows)
        if write:path.write_text(text,encoding='utf8')
        else:expect(path.read_text(encoding='utf8')==text,'Changed table '+name)
    print(f'PASS. Verified {len(tables)} numeric tables including {sum(map(len,tables.values()))} rows.')


if __name__=='__main__':
    main()
