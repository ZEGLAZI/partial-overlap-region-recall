"""Verify and combine all native-image predictions for the compact offline replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def pack(banks, folder):
    with np.load(folder / 'fan_geometry.npz', allow_pickle=False) as g:
        keys = [f'dataset{s}_{n:02d}' for s, n in zip(g['series'], g['frame'])]
    if len(keys) != 67 or {p.stem for p in banks.glob('*.npz')} != set(keys):
        raise ValueError('Expected exactly one completed prediction for each of the 67 frames.')
    boxes, scores, signatures = [], [], set()
    for key in keys:
        with np.load(banks / (key + '.npz'), allow_pickle=False) as b:
            if str(b['key']) != key:
                raise ValueError(f'Wrong frame in {key}.')
            rect, val = b['boxes'], b['scores']
            if rect.shape != (900, 4) or val.shape != (900,) or not np.isfinite(val).all():
                raise ValueError(f'Incomplete candidate bank in {key}.')
            if (rect[:, :2] < 0).any() or (rect[:, 2:] > [1280,1282]).any() or (rect[:,2:] <= rect[:,:2]).any():
                raise ValueError(f'Invalid candidate coordinates in {key}.')
            signatures.add(str(b['signature']))
            boxes.append(rect)
            scores.append(val)
    if len(signatures) != 1:
        raise ValueError('The individual banks have different generator settings.')
    sig = json.loads(signatures.pop())
    for k, path in [('head',folder/'fan_b1_head.npz'), ('geometry',folder/'fan_geometry.npz'), ('program',ROOT/'fan_sam.py')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != sig[k]:
            raise ValueError(f'Bank generator signature no longer matches {path.name}.')
    np.savez_compressed(folder/'fan_candidates.npz', keys=keys, boxes=boxes, scores=scores)
    (folder/'fan_environment.json').write_text(json.dumps(sig, indent=2, sort_keys=True)+'\n','utf8')
    print(f'Packed {len(keys)} frames and {sum(map(len, boxes)):,} candidate boxes.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--banks', type=Path, required=True)
    p.add_argument('--out', type=Path, default=ROOT/'external')
    args = p.parse_args()
    pack(args.banks, args.out)
