"""Convert the archived model outputs to a compact, image-free replay archive."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import zipfile

import numpy as np


DIGEST = {
    8: '037248ca102432df5534fa7e9520ae78f210fba999ff9887e41a753afd980606',
    9: 'ab45fc3dd204d5769b059d8fc17cfcae5de63e239612615e2978ced001662383',
}


def convert(archives, old_data, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with (old_data / 'pairs.csv').open(encoding='utf-8-sig', newline='') as stream:
        frames = list(csv.DictReader(stream))
    geometry, confidence, annotations, offsets = [], [], [], [0]
    for stage in (8, 9):
        name = archives / f'CARD_E{stage}_COMPLET.zip'
        assert hashlib.sha256(name.read_bytes()).hexdigest() == DIGEST[stage]
        with zipfile.ZipFile(name) as archive:
            for frame in frames:
                first = frame['panel'] in ('B1', 'B23', 'ITALY')
                if first != (stage == 8):
                    continue
                key = frame['key']
                member = 'records/' + ('e8_' if first else '') + key + '.npz'
                with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as records:
                    if first:
                        assert str(records['key']) == key
                        box = np.concatenate((records['shared'], records['tail'][1]), axis=1)
                        score = records['scores'][1]
                    else:
                        assert str(records['uid']) == key
                        box, score = records['boxes'], records['scores']
                    gt = records['gt'].reshape(-1, 4)
                box = box.reshape(900, 4)
                assert np.all(box == box.astype(np.int16)) and np.all(gt == gt.astype(np.int16))
                assert np.isfinite(score).all() and len(gt) == int(frame['regions'])
                geometry.append(box.astype(np.int16))
                confidence.append(score.reshape(900))
                annotations.extend(gt.astype(np.int16))
                offsets.append(len(annotations))
    assert all(f['panel'] in ('B1', 'B23', 'ITALY') for f in frames[:613])
    assert len(geometry) == len(frames) == 709 and len(annotations) == 849
    np.savez_compressed(dest / 'candidate_banks.npz', boxes=geometry, scores=confidence,
                        gt=np.array(annotations), offsets=offsets,
                        keys=[f['key'] for f in frames], groups=[f['panel'] for f in frames],
                        seq=[f['sequence'] for f in frames], folds=[int(f['fold']) for f in frames])

    with zipfile.ZipFile(archives / 'CARD_E7_COMPLET.zip') as archive:
        assert json.loads(archive.read('bilan.json'))['mode'] == 'COMPLET'
        cross = json.loads(archive.read('controle_direct.json'))
        by_key = {r['key']: r['grid'] for r in cross}
        assert set(by_key) == {f['key'] for f in frames[:613]}
        with (dest / 'crossed_per_pair.csv').open('w', encoding='utf8', newline='') as stream:
            dst = csv.writer(stream)
            dst.writerow(['key', 'panel', 'seq', 'n'] +
                         [f'select{a}_rank{b}' for a in (13,22,31,38) for b in (13,22,31,38)])
            for f in frames[:613]:
                numbers = np.asarray(by_key[f['key']], dtype=int)
                assert numbers.shape == (4,4) and numbers.min() >= 0 and numbers.max() <= int(f['regions'])
                dst.writerow([f['key'],f['panel'],f['sequence'],f['regions'],*numbers.ravel()])
    print('Packed 709 pairs, 638100 candidate identities and 849 annotations.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('archives','old_data','dest'):
        p.add_argument(name, type=Path)
    opt = p.parse_args()
    convert(opt.archives, opt.old_data, opt.dest)
