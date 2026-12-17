"""Attainable region decisions from an exact area and exact or rounded box overlaps."""
from math import gcd

import numpy as np

from rectangle_geometry import area, common
from paired_rectangles import decision_codes


def encode(intersections, areas_sum, scale):
    """Round IoU half up on an integer grid; scale=0 retains intersection counts."""
    if not scale:
        return intersections.copy()
    union = areas_sum - intersections
    return (2 * scale * intersections + union) // (2 * union)


def intersection_limits(anchor_area, target_area, stored, scale):
    maximum = np.minimum(anchor_area, target_area)
    if scale == 0:
        if np.any((stored < 0) | (stored > maximum)):
            raise ValueError("Invalid intersection count")
        return stored, stored
    if np.any((stored < 0) | (stored > scale)):
        raise ValueError("Invalid rounded IoU")
    total = anchor_area + target_area
    low, high = 2 * stored - 1, 2 * stored + 1
    # Lower ties enter the bin, upper ties enter the next bin.
    lower = np.maximum(0, -((-low * total) // (2 * scale + low)))
    upper = np.minimum(maximum, (high * total - 1) // (2 * scale + high))
    return lower, upper


def horizontal(boxes, x, w):
    return np.maximum(0, np.minimum(x[:, None] + w, boxes[:, 2]) -
                      np.maximum(x[:, None], boxes[:, 0]))


def y_intervals(boxes, horizontal_lengths, thresholds, h):
    # y positions giving at least the requested positive intersection area.
    den = np.maximum(horizontal_lengths, 1)
    need = (thresholds + den - 1) // den
    valid = (horizontal_lengths > 0) & (need <= np.minimum(h, boxes[:, 3] - boxes[:, 1]))
    return boxes[:, 1] + need - h, boxes[:, 3] - need, valid


def checked_boxes(raw, width, height):
    boxes = np.asarray(raw)
    if not boxes.size:
        return np.empty((0, 4), dtype=np.int64)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or boxes.dtype.kind not in 'iu':
        raise ValueError("Expected integer half-open rectangles")
    if np.any(boxes < 0) or np.any(boxes[:, :2] >= boxes[:, 2:]) or np.any(boxes[:, 2:] > [width, height]):
        raise ValueError("Box outside image or empty")
    return boxes.astype(np.int64)


def collect(shape, x, ymin, ymax, intervals, outcomes, possible):
    """Sweep vertical interval endpoints; one row suffices for identical consecutive profiles."""
    w, h = shape
    end = ymax[:, None] + 1
    begins = [ymin[:, None]]
    stops = [end]
    weights = [0]
    radix = 1 + max(1, *(item[0].shape[1] for item in intervals))
    # The cumulative state represents three counts in base radix.
    # Use Python integers if their packed representation could exceed int64.
    state_dtype = object if radix ** 3 - 1 > np.iinfo(np.int64).max else np.int64
    for (lo, hi, valid), weight in zip(intervals, (1, radix, radix * radix)):
        a = np.maximum(ymin[:, None], lo)
        b = np.minimum(ymax[:, None], hi)
        valid = valid & (a <= b)
        begins.append(np.where(valid, a, end))
        stops.append(np.where(valid, b + 1, end))
        weights.extend([weight] * a.shape[1])
    events = np.concatenate(begins + stops, axis=1)
    use = np.r_[True, np.any(events[1:] != events[:-1], axis=1)]
    events, x = events[use], x[use]
    ordering = np.argsort(events, axis=1, kind='stable')
    boundaries = np.take_along_axis(events, ordering, axis=1)
    entries = np.asarray(weights, dtype=state_dtype)
    steps = np.concatenate((entries, -entries))
    state = steps[ordering].cumsum(axis=1)[:, :-1]
    usable = (boundaries[:, 1:] > boundaries[:, :-1]) & (state % radix == 0)
    codes = 2 * ((state // radix) % radix > 0) + (state // (radix * radix) > 0)
    for code in possible - outcomes.keys():
        found = np.flatnonzero(usable & (codes == code))
        if found.size:
            i, j = np.unravel_index(found[0], state.shape)
            left, top = int(x[i]), int(boundaries[i, j])
            outcomes[code] = [left, top, left + w, top + h]


def solve(width, height, side, size, anchors, values, first, second, scale, threshold):
    p, q = threshold
    numbers = (width, height, side, size, scale, p, q)
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in numbers):
        raise ValueError("Expected integer dimensions, scale and threshold")
    width, height, side, size, scale, p, q = map(int, numbers)
    if min(width, height, side, size, p, q) < 1 or p > q or scale not in (0, 10, 100):
        raise ValueError("Invalid geometry, rounding scale or threshold")
    divisor = gcd(p, q)
    p, q = p // divisor, q // divisor
    if size > width * height or 4 * (max(scale, p + q) + 1) * width * height >= np.iinfo(np.int64).max:
        raise ValueError("Unsupported area or dimensions")
    anchors, first, second = [checked_boxes(b, width, height) for b in (anchors, first, second)]
    values = np.asarray(values)
    if values.shape != (len(anchors),) or (values.size and values.dtype.kind not in 'iu'):
        raise ValueError("Expected one integer measurement per anchor")
    values = values.astype(np.int64)
    lower, upper = intersection_limits(area(anchors), size, values, scale)
    if np.any(lower > upper):
        raise ValueError("No compatible rectangle")
    positive = lower > 0
    restricted = upper < np.minimum(area(anchors), size)
    a, b = anchors[positive], anchors[restricted]
    min_area, forbidden_area = lower[positive], upper[restricted] + 1
    lists = first, second
    hit_area = [(p * (area(boxes) + size) + p + q - 1) // (p + q) for boxes in lists]
    outcomes = {}
    possible = {0, 1, 2, 3}
    # Containment of complete query lists implies containment of their hit events.
    fs, ss = [set(map(tuple, boxes)) for boxes in lists]
    if fs <= ss:
        possible.discard(2)
    if ss <= fs:
        possible.discard(1)
    if not len(first):
        possible &= {0, 1}
    if not len(second):
        possible &= {0, 2}
    for w in range(side, min(width, size // side) + 1):
        if size % w:
            continue
        h = size // w
        if h < side or h > height:
            continue
        shape_codes = possible.copy()
        for boxes, cut, bit in zip(lists, hit_area, (2, 1)):
            attainable = np.minimum(w, boxes[:, 2] - boxes[:, 0]) * np.minimum(h, boxes[:, 3] - boxes[:, 1]) >= cut
            if not np.any(attainable):
                shape_codes = {code for code in shape_codes if not code & bit}
        if not (shape_codes - outcomes.keys()):
            continue
        left, right = 0, width - w
        if len(a):
            left = max(left, int(a[:, 0].max()) - w + 1)
            right = min(right, int(a[:, 2].min()) - 1)
        for start in range(left, right + 1, 256):
            x = np.arange(start, min(start + 256, right + 1))
            ymin, ymax = np.zeros_like(x), np.full_like(x, height - h)
            if len(a):
                lo, hi, valid = y_intervals(a, horizontal(a, x, w), min_area, h)
                ymin = np.maximum(ymin, lo.max(axis=1))
                ymax = np.minimum(ymax, hi.min(axis=1))
                valid_x = valid.all(axis=1) & (ymin <= ymax)
                x, ymin, ymax = x[valid_x], ymin[valid_x], ymax[valid_x]
            if not x.size:
                continue
            intervals = [y_intervals(boxes, horizontal(boxes, x, w), cut, h)
                         for boxes, cut in zip((b, *lists), (forbidden_area, *hit_area))]
            collect((w, h), x, ymin, ymax, intervals, outcomes, shape_codes)
            if not (shape_codes - outcomes.keys()):
                break
        if not (possible - outcomes.keys()):
            break
    if not outcomes:
        raise ValueError("No compatible rectangle")
    for code, witness in outcomes.items():
        v = common(anchors, np.asarray([witness]))[:, 0]
        assert area(witness) == size and np.array_equal(encode(v, area(anchors) + size, scale), values)
        assert decision_codes(witness, lists, p, q) == code
    return outcomes
