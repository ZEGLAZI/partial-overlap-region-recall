"""Replay a completed geometric panel with frozen B1 evidence and candidate outputs."""
from pathlib import Path
import collections
import hashlib
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from analyse import csv_out
from transfer import Source, WITHOUT_GEOMETRY, replay, select, write_ids


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''):
            digest.update(chunk)
    return digest.hexdigest()


class Panel:
    def __init__(self):
        self.spec=json.loads((HERE/'manifest.json').read_text('utf8'))
        assert sha(HERE/'external_records.npz')==self.spec['input_sha256']
        assert sha(HERE/'historic_core.py')==self.spec['geometry_code_sha256']
        with np.load(HERE/'external_records.npz',allow_pickle=False) as archive:
            self.data={k:archive[k] for k in archive.files}
        self.frames=self.spec['frames']
        self.keys=self.data['keys']
        self.normal=Source(self.data)
        ptr=self.data['offsets']
        self.labels=[self.data['gt'][a:b] for a,b in zip(ptr[:-1],ptr[1:])]
        assert [f['key'] for f in self.frames]==self.keys.tolist() and len(self.keys)==100
        assert [f['anchor'] for f in self.frames]==[True]*4+[False]*96

    def check_known(self):
        d=self.data
        for i in range(4):
            orders,_=self.normal.orders(d['anchor_windows'][i])
            for j,name in enumerate(d['checked_methods']):
                expected=d['anchor_expected'][i,j]
                if expected[0]<0:
                    continue
                ids=orders[name][:(60 if name=='all60' else 30)]
                assert np.array_equal(select(d['boxes'][i],d['scores'][i],ids),expected)
        for i in range(4,100):
            for m,name in enumerate(WITHOUT_GEOMETRY):
                ids=self.normal.ranks[name][:(60 if name=='all60' else 30)]
                assert np.array_equal(select(d['boxes'][i],d['scores'][i],ids),d['rank_reference'][i-4,m])
        print('Contrôles numériques vérifiés sur les données enregistrées.',flush=True)

    def evaluate(self,group,window_map,output):
        data=self.data
        indices=np.flatnonzero(data['groups']==group)
        nframes,nregions,nseq=self.spec['expected'][group]
        assert len(indices)==nframes and sum(len(self.labels[i]) for i in indices)==nregions
        assert len(set(data['seq'][indices]))==nseq and all(i in window_map for i in indices)
        rows,frames,ids=replay(indices,self.normal,window_map,data['groups'],data['seq'],self.keys,
                               [int(x['ts']) for x in self.frames],data['boxes'],data['scores'],self.labels,-1)
        output.mkdir(exist_ok=True,parents=True)
        csv_out(output/'regions.csv',rows)
        csv_out(output/'frames.csv',frames)
        write_ids(output/'identities.npz',ids)
        index=collections.defaultdict(dict)
        for r in rows:index[r['key'],r['gt']][r['method']]=r
        dominant=collections.Counter(next(iter(x.values()))['seq'] for x in index.values()).most_common(1)[0][0]
        methods=list(next(iter(index.values())))
        checks=[];profiles=[]
        for subset in ['all','omit_largest']:
            included=[r for r in index.values() if subset=='all' or next(iter(r.values()))['seq']!=dominant]
            for ref in methods:
                for t in (.5,.7):
                    diffs=collections.defaultdict(list)
                    a=b=wins=losses=0
                    for r in included:
                        hit=r['joint']['value']>=t
                        other=r[ref]['value']>=t
                        a+=int(hit);b+=int(other)
                        wins+=int(hit and not other);losses+=int(other and not hit)
                        diffs[r['joint']['seq']].append(int(hit)-int(other))
                    checks.append(dict(panel=group,subset=subset,method='joint',ref=ref,threshold=t,n=len(included),
                                       joint=a,baseline=b,gains=wins,losses=losses,difference_pp=100*(a-b)/len(included),
                                       sequence_mean_pp=np.mean([100*np.mean(v) for v in diffs.values()])))
                    if subset=='all':
                        for seq,obs in sorted(diffs.items()):
                            profiles.append(dict(panel=group,seq=seq,method='joint',ref=ref,threshold=t,
                                                 n=len(obs),gains=obs.count(1),losses=obs.count(-1)))
        csv_out(output/'contrasts.csv',checks)
        csv_out(output/'by_sequence.csv',profiles)
        for r in checks:
            if r['subset']=='all' and r['threshold']==.5 and r['ref'] in ('single','mask_single','stereo','direct_greedy','all60'):
                print(group,'joint',r['joint'],'/',r['n'],'contre',r['ref'],r['baseline'],
                      '| gains',r['gains'],'pertes',r['losses'],flush=True)
