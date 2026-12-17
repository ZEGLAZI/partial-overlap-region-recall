"""Build separate overlap-only packets and a direct-decision key from the four image collections."""
import argparse
import configparser
import csv
from decimal import Decimal, ROUND_FLOOR
import hashlib
import io
from itertools import chain
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from precision_geometry import encode
from rectangle_geometry import area, common
from paired_rectangles import decision_codes
from prefix_schedule import saved_lists
from selection import padded

ROOT = Path(__file__).resolve().parent
MOT_SHA = '0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9'
SCALES = (0, 100, 10)
THRESHOLDS = ((1, 2), (7, 10))


def mot_frames(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != MOT_SHA:
        raise ValueError('Different MOT17 annotation/detection release; check the source and hash.')
    def normalized(row, width, height):
        x, y, w, h = map(Decimal, row[2:6])
        bounds = [x - 1, y - 1, x - 1 + w, y - 1 + h]
        result = [min(n, max(0, int((v + Decimal('0.5')).to_integral_value(rounding=ROUND_FLOOR))))
                  for n, v in zip((width, height, width, height), bounds)]
        return result if result[2] > result[0] and result[3] > result[1] else None
    with ZipFile(archive) as z:
        infofiles = sorted(p for p in z.namelist() if p.startswith('train/') and p.endswith('-DPM/seqinfo.ini'))
        assert len(infofiles) == 7
        for info in infofiles:
            folder = info.rsplit('-', 1)[0]
            sequence = folder.split('/')[1]
            config = configparser.ConfigParser()
            config.read_string(z.read(info).decode())
            width, height, length = [config['Sequence'].getint(n) for n in ('imWidth', 'imHeight', 'seqLength')]
            sample = [1 + (2*j + 1)*length//10 for j in range(5)]
            detections = {}
            for name in ('DPM','FRCNN','SDP'):
                data = {n: [] for n in sample}
                with z.open(folder + '-' + name + '/det/det.txt') as stream:
                    for row in csv.reader(io.TextIOWrapper(stream, encoding='ascii')):
                        if not row or int(row[0]) not in data:
                            continue
                        box = normalized(row, width, height)
                        if box is not None:
                            data[int(row[0])].append((Decimal(row[6]), box))
                detections[name] = {n: [box for _, box in sorted(v, key=lambda val: -val[0])[:20]]
                                    for n, v in data.items()}
            labels = {n: [] for n in sample}
            ground = z.read(folder + '-DPM/gt/gt.txt')
            assert all(z.read(folder + '-' + n + '/gt/gt.txt') == ground for n in ('FRCNN', 'SDP'))
            for row in csv.reader(io.StringIO(ground.decode('ascii'))):
                if not row or int(row[0]) not in labels or (int(row[6]), int(row[7])) != (1, 1):
                    continue
                box = normalized(row, width, height)
                if box is not None:
                    labels[int(row[0])].append(box)
            for n in sample:
                yield ('MOT17', sequence, f'{sequence}/{n}', width, height, 1,
                       *(detections[m][n] for m in ('DPM', 'FRCNN', 'SDP')), labels[n])


def road_frames():
    g = np.load(ROOT/'external/fan_geometry.npz', allow_pickle=False)
    sample = json.loads((ROOT/'external/fan_overlap_only.json').read_text('utf8'))
    with np.load(ROOT/'external/fan_candidates.npz', allow_pickle=False) as fan_bank:
        by_key = {str(k): i for i, k in enumerate(fan_bank['keys'])}
    for frame in sample['frames']:
        k = frame['key']
        i = by_key[k]
        gt = g['boxes'][g['offsets'][i]:g['offsets'][i+1]]
        yield ('Fan', k.split('_')[0], k, sample['width'], sample['height'], sample['min_side'],
               frame['anchors'], frame['first_list'], frame['second_list'], gt)
    bank = np.load(ROOT/'inputs/candidate_banks.npz', allow_pickle=False)
    index = {str(k): i for i, k in enumerate(bank['keys'])}
    original = saved_lists(ROOT/'results/response_ids.npz')
    methods = saved_lists(ROOT/'results/external_direct_ids.npz')
    with (ROOT/'results/external_direct_frames.csv').open(encoding='utf-8-sig', newline='') as stream:
        for frame in csv.DictReader(stream):
            k, group = frame['key'], 'CARD-' + frame['panel']
            i = index[k]
            boxes = padded(bank['boxes'][i], -1)
            gt = bank['gt'][bank['offsets'][i]:bank['offsets'][i + 1]]
            yield (group, frame['sequence'], k, 1280, 1282, 13, boxes[original[k, 'all60'][1]],
                   boxes[methods[k, 'joint'][1]], boxes[methods[k, 'direct_greedy'][1]], gt)


def dump(path, values):
    path.write_text(json.dumps(values, separators=(',', ':'), ensure_ascii=True) + '\n', encoding='utf8')


def crack_frames(source):
    for r in json.loads(source.read_text('utf8')):
        yield tuple(r[k] for k in ('group','sequence','key','width','height','min_side','anchors','first','second','gt'))


def export(archive, cracks, dest):
    packets = {n: {'scale': n, 'frames': []} for n in SCALES}
    truth = []
    for group, seq, key, width, height, side, anchors, first, second, gt in chain(road_frames(), mot_frames(archive), crack_frames(cracks)):
        anchors, first, second, gt = [np.asarray(x, dtype=np.int64).reshape(-1,4) for x in (anchors, first, second, gt)]
        measured, target_area = common(anchors, gt), area(gt)
        asum = area(anchors)[:, None] + target_area
        meta = dict(group=group, sequence=seq, key=key, width=width, height=height, min_side=side,
                    anchors=anchors.tolist(), first=first.tolist(), second=second.tolist())
        for scale, packet in packets.items():
            saved = encode(measured, asum, scale)
            frame = dict(meta, targets=[dict(area=int(a), values=saved[:,j].tolist()) for j, a in enumerate(target_area)])
            packet['frames'].append(frame)
        for j, box in enumerate(gt):
            codes = [int(decision_codes(box, (first,second), *t)) for t in THRESHOLDS]
            truth.append(dict(group=group, sequence=seq, key=key, j=j, codes=codes))
    dest.mkdir(parents=True, exist_ok=True)
    for scale, packet in packets.items():
        dump(dest/f'overlap_{scale}.json', packet)
    dump(dest/'direct_decisions.json', truth)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mot17_labels', type=Path)
    parser.add_argument('crackforest_frames', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    export(args.mot17_labels, args.crackforest_frames, args.destination)
