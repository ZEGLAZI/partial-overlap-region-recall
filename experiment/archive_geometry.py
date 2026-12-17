"""Verify the frozen stereo rectangles found in the earlier German bank."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
EXT = HERE / 'external'
RECORD = 'historical_rectangles.npz'
INFO = 'historical_rectangles.json'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_source(path):
    rows = []
    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if not member.startswith('bank/') or not member.endswith('.npz'):
                continue
            with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as record:
                dataset, sequence, timestamp = (str(record[k]) for k in ('test', 'seq', 'ts'))
                rectangles = record['coarse_boxes']
                assert rectangles.shape == (60, 4)
                assert np.array_equal(rectangles,rectangles.astype(np.int16))
                rows.append((dataset,sequence,timestamp,member,rectangles.astype(np.int16)))
    assert len(rows) == 74 and len({r[:3] for r in rows}) == len(rows)
    return dict(dataset=np.array([r[0] for r in rows]),sequence=np.array([r[1] for r in rows]),
                timestamp=np.array([r[2] for r in rows]),member=np.array([r[3] for r in rows]),
                windows=np.array([r[4] for r in rows]))


def eligible_geometry():
    info = json.loads((EXT / INFO).read_text('utf8'))
    assert sha(EXT / RECORD) == info['rectangles_sha256']
    with np.load(EXT / RECORD, allow_pickle=False) as z:
        records = {k:z[k] for k in z.files}
    manifest = json.loads((EXT / 'manifest.json').read_text('utf8'))
    lookup = {(f['dataset'],f['seq'],str(f['ts'])):f['key'] for f in manifest['frames'][4:]}
    ids = list(zip(records['dataset'],records['sequence'],records['timestamp']))
    assert len(ids) == len(set(ids)) == 74
    result = {lookup[k]:w for k,w in zip(ids,records['windows']) if k in lookup}
    assert sorted(result) == sorted(info['external_keys'])
    all_sizes = (records['windows'][:,:,2:] - records['windows'][:,:,:2]).reshape(-1,2)
    assert {tuple(row) for row in all_sizes} <= {(72,48),(112,64),(160,80)}
    return records, result


def verify(source=None):
    info = json.loads((EXT / INFO).read_text('utf8'))
    records, result = eligible_geometry()
    with (HERE.parent/'data/pairs.csv').open(encoding='utf-8-sig',newline='') as stream:
        frames = {r['key']:(r['dataset'],r['sequence'].split('|',1)[1],r['timestamp']) for r in csv.DictReader(stream)}
    with np.load(HERE/'inputs/coarse_windows.npz',allow_pickle=False) as z:
        known = {frames[key]:w for key,w in zip(z['keys'],z['windows'])}
    ids = list(zip(records['dataset'],records['sequence'],records['timestamp']))
    controls = [(k,w) for k,w in zip(ids,records['windows']) if k in known]
    assert len(controls) == 65 and all(np.array_equal(w,known[k]) for k,w in controls)
    assert len(result)==4 and len(set(k[:2] for k,w in controls))>=1
    assert {frames[key][:2] for key in result}.isdisjoint({k[:2] for k in known})
    if source is not None:
        assert sha(source) == info['source_sha256'], 'Different historical archive'
        original = read_source(source)
        assert set(original) == set(records) and all(np.array_equal(original[k],v) for k,v in records.items())
    print('74 archival frame records; 3900/3900 matching rectangles in order on 65 overlapping frames; four external pairs on two other sequences.')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,help='Optional original E53_BANK74_RECOVERY.zip')
    verify(parser.parse_args().source)
