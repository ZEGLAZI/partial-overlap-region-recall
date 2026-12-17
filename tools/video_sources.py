"""Reconstruct the video panels from versioned third-party sources outside Git."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

from inputs import RECORDS, copy, emit, fingerprint

MOT17 = 'https://motchallenge.net/data/MOT17Labels.zip'
CHECKSUM = '0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9'


def command(work, script, *args):
    subprocess.run([sys.executable,'-B',script,*args], cwd=work, check=True)


def check_mot17(path):
    actual = {}
    for stem in ('frames','custodian','packet','direct_decisions','overlap_0'):
        name = stem+'.json'
        data = json.loads((path/name).read_bytes())
        payload = json.dumps(data, sort_keys=True, separators=(',',':')).encode()
        actual[name] = hashlib.sha256(payload).hexdigest()
    digests = (json.dumps(actual,sort_keys=True,indent=2)+'\n').encode()
    if hashlib.sha256(digests).hexdigest()!=fingerprint('checks/mot17.json'):
        raise ValueError('Unexpected MOT17 panel. Check the original release and the cache.')


def mot17(work, cache, download, videos):
    # The cache can be reused without keeping the original label archive.
    panels = cache/'mot17'
    if not panels.exists():
        archive = cache/'MOT17Labels.zip'
        if not archive.is_file():
            if not download:
                raise FileNotFoundError(f'Provide {archive} or use --download.')
            with urlopen(MOT17,timeout=120) as response:
                data = response.read(32*1024*1024)
            if hashlib.sha256(data).hexdigest() != CHECKSUM:
                raise ValueError('Unexpected MOT17Labels.zip. Check the upstream release.')
            archive.write_bytes(data)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != CHECKSUM:
            raise ValueError(f'Unexpected source archive {archive}')
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            directory = Path(tmp)/'panels'
            command(work,'experiment/mot17_panels.py',archive,directory)
            check_mot17(directory)
            directory.rename(panels)
    check_mot17(panels)
    for name in ['frames','custodian','packet']:
        copy(panels/(name+'.json'),work/'curator/inputs'/(name+'.json'))
    print('PASS. Verified the two MOT17 panels.',flush=True)
    if videos:
        return
    for name in ['overlap_0','direct_decisions']:
        static = json.loads((RECORDS/'mixed'/(name+'.json')).read_bytes())
        mot = json.loads((panels/(name+'.json')).read_bytes())
        # Keep the original frame order, also used to break ties.
        split = next(i for i,row in enumerate(static) if row['group']=='CFD')
        combined = static[:split]+mot+static[split:]
        value = dict(scale=0,frames=combined) if name=='overlap_0' else combined
        emit(work/'experiment/precision_inputs'/(name+'.json'),value)


def rebuild(work, cache, download, videos=False):
    cache.mkdir(parents=True, exist_ok=True)
    mot17(work,cache,download,videos)
    flags = ['--download'] if download else []
    command(work,'curator/export_transfer.py',cache,'curator/transfer',*flags)
    command(work,'v2/external.py',cache,'v2/mot15_full',*flags)
    # Private answers and input detections stay in the local working area.
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp)/'raw'
        command(work,'reuse/stage.py',cache,folder,*flags)
        command(work,'reuse/predict.py',folder/'detections.json',folder/'queries.json')
        command(work,'reuse/reply.py',folder)
        inputs = work/'reuse/inputs'
        inputs.mkdir()
        for name in ('record.json','queries.json','replies.dat'):
            shutil.copyfile(folder/name,inputs/name)
    if videos:
        (work/'reuse/output').mkdir()
        (work/'reuse/expected.sha256').write_text(fingerprint('six/digests.json'))
        return
    copy('mixed/counts.csv',work/'average/mixed_answers.csv')
    copy('six/digests.json',work/'reuse/output/digests.json')
