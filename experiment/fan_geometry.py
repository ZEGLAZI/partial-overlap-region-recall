"""Rebuild prompt locations and component annotations for the public stereo series."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from selection import nms_fill

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'external'))
import historic_core as core

HEIGHT, WIDTH = 1282, 1280
SERIES = (22, 40, 5)
OMIT_SERIES_2 = {6, 7, 8, 13, 14, 15, 21, 22, 23, 37, 38, 39}


def image(source, rel, blobs):
    p = source / (rel + '.png')
    raw = p.read_bytes()
    expected = blobs[rel]
    got = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if got != expected:
        raise ValueError(f'Git blob mismatch for {rel}.')
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f'Unreadable PNG {rel}.')
    return img


def rectangle_totals(array, rects):
    integral = cv2.integral(array.astype(np.float64))
    x1, y1, x2, y2 = rects.T
    return integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]


def propose(disparity, series, index):
    disp = cv2.resize(disparity.astype(np.float32), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    valid = disp > 0
    road = disp[HEIGHT // 2:]
    reference = np.median(road[road > 0]) if np.any(road > 0) else 0
    deficit = np.where(valid, np.maximum(reference - disp, 0), 0)
    rects = np.asarray(list(core.proposal_rects(HEIGHT, WIDTH)), dtype=np.int32)
    count = rectangle_totals(valid, rects)
    area = np.prod(rects[:, 2:] - rects[:, :2], axis=1)
    score = np.divide(rectangle_totals(deficit, rects), count, out=np.zeros_like(count), where=count >= area/2)
    ids = nms_fill(rects, np.argsort(-score, kind='stable'), [], .30, 60)
    windows = rects[ids]
    prompts = np.empty((len(windows), 5, 2), dtype=np.float64)
    for rank, rect in enumerate(windows):
        x1, y1, x2, y2 = rect
        centre = np.asarray(core.e52_center(rect))
        local = np.where(valid[y1:y2, x1:x2], deficit[y1:y2, x1:x2], -np.inf)
        if np.isfinite(local.max()):
            yy, xx = np.where(local == local.max())
            positions = np.column_stack((xx + x1, yy + y1))
            peak = positions[np.argmin(np.sum((positions - centre)**2, axis=1))]
        else:
            peak = centre
        key = f'FAN|dataset{series}|{index:02d}|{rank}'
        prompts[rank] = [peak, centre, *(core.e52_random(rect, s, key) for s in core.E52_RANDOM_SEEDS)]
    return windows, prompts


def annotate(label, points):
    foreground = np.any(label != 0, axis=-1) if label.ndim == 3 else label != 0
    n, components, stats, _ = cv2.connectedComponentsWithStats(
        foreground.astype(np.uint8), connectivity=8)
    h, w = foreground.shape
    # Pixel centres in the canonical image map into native pixel cells.
    xy = np.floor((points + .5) * [w/WIDTH, h/HEIGHT]).astype(int)
    xy = np.clip(xy, [0, 0], [w-1, h-1])
    comp_ids = components[xy[..., 1], xy[..., 0]]
    left = stats[1:, :2]
    right = left + stats[1:, 2:4]
    scale = np.array([WIDTH/w, HEIGHT/h])
    boxes = np.column_stack((np.floor(left * scale), np.ceil(right * scale))).astype(np.int32)
    assert len(boxes) == n - 1
    return comp_ids, boxes, np.array([w, h])


def build(source, dest):
    blobs = json.loads((ROOT / 'external/fan_blobs.json').read_text('utf8'))['hashes']
    all_windows, all_points, locations, boxes, offsets, sizes, series_ids, frame_ids, primary = [], [], [], [], [0], [], [], [], []
    for s, frames in enumerate(SERIES, 1):
        for i in range(1, frames + 1):
            disp = image(source, f'dataset{s}/disp_tg/{i:02d}', blobs)
            win, pts = propose(disp, s, i)
            # The annotation is opened only after all potential prompts are fixed.
            label = image(source, f'dataset{s}/label/{i:02d}', blobs)
            if label.shape[:2] != disp.shape:
                raise ValueError('Label and disparity shape mismatch.')
            loc, box, size = annotate(label, pts)
            all_windows.append(win)
            all_points.append(pts)
            locations.append(loc)
            boxes.append(box)
            offsets.append(offsets[-1] + len(box))
            sizes.append(size)
            series_ids.append(s)
            frame_ids.append(i)
            primary.append(s != 2 or i not in OMIT_SERIES_2)
    assert len(primary) == 67 and sum(primary) == 55
    np.savez_compressed(dest, windows=np.array(all_windows, dtype=np.int16), points=all_points,
                        point_components=locations, boxes=np.concatenate(boxes), offsets=offsets,
                        native_wh=sizes, series=series_ids, frame=frame_ids, primary=primary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Root of the pinned public data checkout.')
    parser.add_argument('--out', type=Path, default=ROOT/'external/fan_geometry.npz')
    args = parser.parse_args()
    build(args.source, args.out)
