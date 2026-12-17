"""Compare the two frozen joint window policies on complete additional sequences."""
from pathlib import Path
import argparse
import collections
import contextlib
import csv
import hashlib
import json
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE / 'external'
sys.path.insert(0,str(EXT))
from archive_geometry import eligible_geometry, sha
from evaluate import Panel
from geometry_run import from_checkpoint
from selection import overlap, padded
from transfer import select, write_ids

METHODS = ('joint','direct_greedy')
PANELS = {'E4E68':'A','STRESS':'B'}
LIMIT = 2 ** 18


def specification():
    files = [EXT/n for n in ('manifest.json','external_records.npz','historic_core.py','geometry_run.py','evaluate.py')]
    files += [HERE/n for n in ('selection.py','acquisition.py','analyse.py','transfer.py','transfer_design.json')]
    return hashlib.sha256(''.join(sha(f) for f in files).encode()).hexdigest()


def read_verified_windows(path, panel):
    """Recover raw-derived geometry only when the matching source anchor also verifies."""
    path = Path(path)
    ctx = contextlib.nullcontext(None) if path.is_dir() else zipfile.ZipFile(path)
    with ctx as arc:
        def read(name, limit):
            if arc is None:
                exact = path / name
                if exact.stat().st_size > limit:
                    raise ValueError('Record size is inconsistent')
                return exact.read_bytes()
            info = arc.getinfo(name)
            if info.file_size > limit:
                raise ValueError('Record size is inconsistent')
            return arc.read(info)

        status = json.loads(read('status.json',LIMIT))
        spec = specification()
        if status['specification'] != spec or status['sources'] != panel.spec['revisions']:
            raise ValueError('Archive belongs to a different experiment')
        if status['expected'] != panel.spec['expected'] or set(status['versions']) != {'opencv','numpy','scipy'}:
            raise ValueError('Different panel definition or environment record')
        by_key = {f['key']:i for i,f in enumerate(panel.frames)}
        known, anchors = {}, set()
        for key,digest in status['window_sha256'].items():
            if key not in by_key:
                raise ValueError('Unknown frame')
            i = by_key[key]
            f = panel.frames[i]
            content = read('windows/'+key+'.npz',12000)
            signature = hashlib.sha256(json.dumps([spec,key,f['hashes'],status['versions']],sort_keys=True).encode()).hexdigest()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError('Window record checksum mismatch')
            w = from_checkpoint(content,signature)
            if f['anchor']:
                if not np.array_equal(w,panel.data['anchor_windows'][i]) or not status['anchor_match'].get(f['dataset']):
                    raise ValueError('The original sixty anchor rectangles do not match')
                anchors.add(f['dataset'])
            else:
                known[key] = w
        if status['processed_pairs'] != len(known):
            raise ValueError('Incomplete set of declared window records')
        if any(panel.frames[by_key[k]]['dataset'] not in anchors for k in known):
            raise ValueError('A source calibration anchor is missing')
        if status['complete'] and (len(known)!=96 or set(status['complete_panels'])!=set(PANELS)):
            raise ValueError('Archive declares completion without both panels')
    return known


def merge_current(panel, archives):
    _, archived = eligible_geometry()
    windows = dict(archived)
    source = dict.fromkeys(archived,'archived stereo')
    for path in archives:
        for key,w in read_verified_windows(path,panel).items():
            if key in windows and not np.array_equal(w,windows[key]):
                raise ValueError('Conflicting source geometry for '+key)
            windows[key] = w
            source[key] = 'archived and recomputed' if key in archived else 'recomputed stereo'
    return windows,source


def csv_rows(file, rows):
    with file.open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(output, tables=None, archives=(), show=True):
    panel = Panel()
    windows, provenance = merge_current(panel,archives)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    by_seq = collections.defaultdict(list)
    frames, regions, ids = [], [], []
    ceilings = {}
    for i,f in enumerate(panel.frames[4:],4):
        tag = PANELS[f['group']]
        key = f['key']
        by_seq[tag,f['sequence_key']].append(i)
        gt = panel.labels[i]
        boxes = panel.data['boxes'][i]
        ceilings[i] = overlap(padded(boxes,-1),gt).max(axis=0)
        if key not in windows:
            continue
        policies,_ = panel.normal.orders(windows[key])
        scores = panel.data['scores'][i]
        plans = [policies[m][:30] for m in METHODS]
        chosen = [select(boxes,scores,w) for w in plans]
        for m,w,c in zip(METHODS,plans,chosen):
            assert len(set(w))==30 and len(set(c))==20 and set(c//15)<=set(w)
            ids.append((key,m,w,c))
        values = [overlap(padded(boxes[c],-1),gt).max(axis=0) for c in chosen]
        common = dict(panel=tag,sequence=f['sequence_key'],key=key,timestamp=f['ts'])
        for j,(a,b) in enumerate(zip(*values)):
            assert max(a,b)<=ceilings[i][j]
            regions.append(dict(**common,region=j,intersection_iou=float(a),direct_iou=float(b),full_bank_iou=float(ceilings[i][j])))
        frames.append(dict(**common,source=provenance[key],n_regions=len(gt),
                           common_windows=len(set(plans[0])&set(plans[1])),
                           common_outputs=len(set(chosen[0])&set(chosen[1]))))
    seqs=[]
    for (tag,seq),indices in by_seq.items():
        subset=[r for r in regions if (r['panel'],r['sequence'])==(tag,seq)]
        n_measured=sum(panel.frames[i]['key'] in windows for i in indices)
        n_expected=sum(len(panel.labels[i]) for i in indices)
        state='complete' if n_measured==len(indices) else 'partial' if n_measured else 'pending'
        row=dict(panel=tag,sequence=seq,status=state,pairs_total=len(indices),pairs_measured=n_measured,
                 regions_total=n_expected,regions_measured=len(subset))
        for t,label in [(0.50,'50'),(0.70,'70')]:
            row['bank'+label]=sum(int((ceilings[i]>=t).sum()) for i in indices)
            values=[(r['intersection_iou']>=t,r['direct_iou']>=t) for r in subset]
            a=sum(x for x,y in values); b=sum(y for x,y in values)
            win=sum(x and not y for x,y in values); loss=sum(y and not x for x,y in values)
            assert a-b==win-loss
            for field,value in zip(('intersection','direct','gains','losses','net'),(a,b,win,loss,a-b)):
                row[field+label]=value if n_measured else ''
        seqs.append(row)
    assert len(seqs)==11 and sum(r['pairs_total'] for r in seqs)==96 and sum(r['regions_total'] for r in seqs)==108
    csv_rows(output/'external_direct_sequences.csv',seqs)
    csv_rows(output/'external_direct_frames.csv',frames)
    csv_rows(output/'external_direct_regions.csv',regions)
    write_ids(output/'external_direct_ids.npz',ids)
    if tables is not None:
        path=Path(tables);path.mkdir(parents=True,exist_ok=True)
        rows=[]
        for r in seqs:
            if r['status']!='complete':
                continue
            name=r['sequence'].split('/')[-1].replace('_',r'\_')
            values=[r['panel'],name,r['pairs_total'],r['regions_total'],r['bank50'],
                    f"{r['intersection50']} / {r['direct50']}",f"{r['intersection70']} / {r['direct70']}",
                    f"{r['gains50']} / {r['losses50']}"]
            rows.append(' & '.join(map(str,values))+r' \\')
        (path/'decision_external_direct.tex').write_text('\n'.join(rows)+'\n',encoding='utf8')
    if show:
        for r in seqs:
            if r['status']=='complete':
                print(r['panel'],r['sequence'],f"{r['intersection50']} / {r['regions_total']} contre {r['direct50']} / {r['regions_total']}",'| gains',r['gains50'],'pertes',r['losses50'])
            elif r['status']=='partial':
                print(r['panel'],r['sequence'],'| bilan partiel',r['pairs_measured'],'/',r['pairs_total'],'paires',
                      '| régions mesurées',r['regions_measured'],'| intersection',r['intersection50'],'direct',r['direct50'])
        for tag in PANELS.values():
            group=[r for r in seqs if r['panel']==tag]
            completed=[r for r in group if r['status']=='complete']
            signs=[sum(test(r['net50']) for r in completed) for test in (lambda d:d>0,lambda d:d==0,lambda d:d<0)]
            print('Panel',tag,'| séquences complètes',len(completed),'/',len(group),
                  '| favorables / égales / défavorables',*signs)
    return seqs


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--tables',type=Path)
    parser.add_argument('--archive',type=Path,action='append',default=[],help='Full or partial CARD validation ZIP or its extracted directory')
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without Python optimization.')
    compare(args.out,args.tables,args.archive)
