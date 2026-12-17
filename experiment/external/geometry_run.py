"""Recover original stereo windows on CPU, then apply the pre-existing scheduling rules.

The labelled masks and the GT are never read by the stereo reconstruction.
"""
from pathlib import Path, PurePosixPath
import getpass
import hashlib
import io
import json
import os
import shutil
import sys
import time
import zipfile

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate import Panel, sha


class Inputs:
    def __init__(self,frames,spec,roots,scratch,online):
        self.spec=spec
        self.online=online
        self.cache=Path(scratch)
        self.cache.mkdir(parents=True,exist_ok=True)
        self.token=None
        self.files={}
        self.raw={}
        wanted={f[key] for f in frames for key in ('C','L','R')}
        suffixes={PurePosixPath(p).name for p in wanted}
        def match(path):
            parts=PurePosixPath(path.replace('\\','/')).parts
            for n in (4,5,6):
                tail='/'.join(parts[-n:])
                if tail in wanted:return tail
            return None
        for root in roots:
            if not root.is_dir():
                continue
            for folder,_,names in os.walk(root):
                for name in names:
                    path=Path(folder)/name
                    if name in suffixes:
                        k=match(path.as_posix())
                        if k:self.files.setdefault(k,[]).append((path,None))
                    if path.suffix.lower()=='.zip':
                        try:
                            with zipfile.ZipFile(path) as ar:
                                for item in ar.infolist():
                                    if PurePosixPath(item.filename).name in suffixes:
                                        k=match(item.filename)
                                        if k:self.files.setdefault(k,[]).append((path,item))
                        except (OSError,zipfile.BadZipFile):
                            continue

    def authenticate(self):
        if self.token is not None:
            return self.token
        self.token=os.environ.get('HF_TOKEN') or ''
        if not self.token:
            try:
                from kaggle_secrets import UserSecretsClient
                self.token=UserSecretsClient().get_secret('HF_TOKEN') or ''
            except Exception:
                pass
        if not self.token:
            self.token=getpass.getpass('Jeton Hugging Face autorisé pour CARD (saisie masquée) : ').strip()
        if not self.token:raise RuntimeError('Un jeton Hugging Face ou les images CARD montées sont nécessaires.')
        return self.token

    def resolve(self,frame,field):
        rel=frame[field];expected=frame['hashes'][('C','L','R').index(field)]
        if expected in self.raw:
            return self.raw[expected]
        for path,member in self.files.get(rel,[]):
            if member is None:
                target=path
            else:
                target=self.cache/('raw_'+expected+Path(rel).suffix)
                if not target.is_file() or sha(target)!=expected:
                    with zipfile.ZipFile(path) as ar, ar.open(member) as src, target.open('wb') as dest:
                        shutil.copyfileobj(src,dest,length=1024**2)
            if sha(target)==expected:
                self.raw[expected]=target
                return target
        if not self.online:raise FileNotFoundError('source CARD absente ou différente sur les volumes montés')
        from huggingface_hub import hf_hub_download
        repo=self.spec['repos'][frame['dataset']]
        args=dict(repo_id=repo,filename=rel,repo_type='dataset',revision=self.spec['revisions'][repo])
        try:
            path=Path(hf_hub_download(**args,local_files_only=True))
        except Exception:
            token=self.authenticate()
            for attempt in range(3):
                try:
                    path=Path(hf_hub_download(**args,token=token,cache_dir=str(self.cache/'hf')))
                    break
                except Exception as exc:
                    code=getattr(getattr(exc,'response',None),'status_code',None)
                    if code in (401,403,404) or attempt==2:
                        raise RuntimeError(f'Lecture CARD impossible pour {repo}, HTTP {code or "indisponible"}') from None
                    time.sleep(2**attempt)
        if sha(path)!=expected:raise ValueError('Les octets diffèrent du fichier original verrouillé.')
        self.raw[expected]=path
        return path


def geometry(frame,inputs,core):
    files={frame[k]:inputs.resolve(frame,k) for k in ('C','L','R')}
    core.download=files.__getitem__
    core.set_repo=lambda repo:None
    core.REPOS=inputs.spec['repos']
    if frame['seq'] not in core.CAL:core.CAL.clear()
    entry=dict(frame,image_id=frame['sequence_key']+'|'+frame['ts'])
    windows=core.e52_coarse_pool(frame['dataset'],entry)[0]
    if windows.shape!=(60,4) or not np.isfinite(windows).all():
        raise ValueError('Le nombre de fenêtres stéréo diffère du calcul initial.')
    return windows.astype(np.int16)


def from_checkpoint(content,signature):
    with np.load(io.BytesIO(content),allow_pickle=False) as d:
        result=d['windows']
        if str(d['signature'])!=signature or result.shape!=(60,4) or result.dtype!=np.int16:
            raise ValueError('Incompatible checkpoint')
        sizes=result[:,2:]-result[:,:2]
        if not all(tuple(q) in {(72,48),(112,64),(160,80)} for q in sizes):
            raise ValueError('Invalid stereo window size')
        return result


def pack(output,folder,records,status):
    dest=output/('CARD_Validation_96_Resultats.zip' if status['complete'] else 'CARD_Validation_96_Partiel.zip')
    temp=dest.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as ar:
        ar.writestr('status.json',json.dumps(status,ensure_ascii=True,indent=2))
        for f in sorted(records.glob('*.npz')):ar.write(f,'windows/'+f.name)
        for group in status['complete_panels']:
            for f in sorted((folder/group).iterdir()):
                ar.write(f,group+'/'+f.name)
    with zipfile.ZipFile(temp) as ar:
        if ar.testzip() is not None:raise ValueError('Output archive validation failed')
    temp.replace(dest)
    return dest


def main(output,scratch,roots,online=True,self_test=False):
    panel=Panel()
    panel.check_known()
    if self_test:return None
    import cv2
    import scipy
    import historic_core as core
    cv2.setNumThreads(1)
    output=Path(output);scratch=Path(scratch)
    output.mkdir(parents=True,exist_ok=True)
    package_files=[HERE/'manifest.json',HERE/'external_records.npz',HERE/'historic_core.py',HERE/'geometry_run.py',
                   HERE/'evaluate.py',*(HERE.parent/n for n in ('selection.py','acquisition.py','analyse.py','transfer.py','transfer_design.json'))]
    specification=hashlib.sha256(''.join(sha(f) for f in package_files).encode()).hexdigest()
    folder=output/('CARD_96_checkpoint_'+specification[:12]);records=folder/'windows'
    records.mkdir(parents=True,exist_ok=True)
    raw=Inputs(panel.frames,panel.spec,[Path(r) for r in roots],scratch,online)
    versions=dict(opencv=cv2.__version__,numpy=np.__version__,scipy=scipy.__version__)
    status=dict(complete=False,complete_panels=[],specification=specification,versions=versions,anchor_match={},
                reference_environment=panel.spec['reference_environment'],sources=panel.spec['revisions'],
                raw_stereo_references=3,expected=panel.spec['expected'],errors={},window_sha256={})
    signature={f['key']:hashlib.sha256(json.dumps([specification,f['key'],f['hashes'],versions],sort_keys=True).encode()).hexdigest()
               for f in panel.frames}
    bykey={f['key']:i for i,f in enumerate(panel.frames)}
    def import_archive(file):
        try:
            with zipfile.ZipFile(file) as ar:
                st=json.loads(ar.read('status.json'))
                if st.get('specification')!=specification or st.get('versions')!=versions:return
                for key,digest in st.get('window_sha256',{}).items():
                    if key not in bykey:continue
                    target=records/(key+'.npz')
                    if target.is_file():continue
                    member=ar.getinfo('windows/'+key+'.npz')
                    if member.file_size>12000:continue
                    content=ar.read(member)
                    if hashlib.sha256(content).hexdigest()!=digest:continue
                    from_checkpoint(content,signature[key])
                    target.write_bytes(content)
        except (OSError,KeyError,ValueError,zipfile.BadZipFile):
            return
    for where in [output,*map(Path,roots)]:
        if not where.is_dir():continue
        for name in ('CARD_Validation_96_Partiel.zip','CARD_Validation_96_Resultats.zip'):
            found=where.glob(name) if where==output else where.rglob(name)
            for path in found:import_archive(path)
    windows={}
    def one(i):
        f=panel.frames[i];key=f['key'];cp=records/(key+'.npz');w=None
        if cp.is_file():
            try:w=from_checkpoint(cp.read_bytes(),signature[key])
            except (OSError,ValueError,zipfile.BadZipFile):pass
        if w is None:
            w=geometry(f,raw,core)
            if i<4 and not np.array_equal(w,panel.data['anchor_windows'][i]):
                raise ValueError('Les 60 fenêtres témoins ne correspondent pas aux coordonnées archivées.')
            contents=io.BytesIO()
            np.savez_compressed(contents,signature=signature[key],windows=w)
            temp=cp.with_suffix('.partial');temp.write_bytes(contents.getvalue());temp.replace(cp)
        if i<4 and not np.array_equal(w,panel.data['anchor_windows'][i]):
            raise ValueError('Témoin incompatible')
        status['window_sha256'][key]=sha(cp)
        windows[i]=w
    try:
        for i in range(4):
            frame=panel.frames[i]
            try:
                one(i);status['anchor_match'][frame['dataset']]=True
            except Exception as exc:
                status['anchor_match'][frame['dataset']]=False
                status['errors'][frame['key']]=type(exc).__name__+': '+str(exc)[:155]
            print('Témoin',frame['dataset'],status['anchor_match'][frame['dataset']],flush=True)
        for i in range(4,100):
            frame=panel.frames[i]
            if not status['anchor_match'].get(frame['dataset']):
                continue
            try:one(i)
            except Exception as exc:
                status['errors'][frame['key']]=type(exc).__name__+': '+str(exc)[:155]
            if (i-3)%8==0:print('Paires terminées',sum(j>=4 for j in windows),'/ 96',flush=True)
        for group in panel.spec['expected']:
            required=np.flatnonzero(panel.data['groups']==group)
            if all(i in windows for i in required):
                panel.evaluate(group,windows,folder/group)
                status['complete_panels'].append(group)
        status['complete']=set(status['complete_panels'])==set(panel.spec['expected'])
    finally:
        status['processed_pairs']=sum(i>=4 for i in windows)
        archive=pack(output,folder,records,status)
        print('Paires',status['processed_pairs'],'/ 96 | panels complets',status['complete_panels'],flush=True)
        if status['errors']:
            print('Premier diagnostic',next(iter(status['errors'].values())),flush=True)
        print('Résultat',archive,flush=True)
    return archive
