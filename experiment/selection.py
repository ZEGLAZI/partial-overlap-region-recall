"""Selection from a frozen bank. Test annotations never enter these functions."""
from dataclasses import dataclass

import numpy as np


IMAGE_LIMIT = np.array([1280, 1282, 1280, 1282])
HARD = {f'hard{t}': t / 100 for t in (30, 45, 60, 70, 90)}
STANDARD = [*HARD, 'soft_linear', 'soft_gaussian']
PROPOSED = ['target_prior', 'transport', 'mixture', 'singleton_nms', 'undivided']


def margins(fold):
    return np.array([-5, -3, 5, 3]) if fold in (0, 4) else np.array([-5, -4, 5, 4])


def overlap(a, b):
    """Cartesian box IoU in half-open coordinates, including fractional proxies."""
    a = np.asarray(a).reshape(-1, 4).astype(np.float64, copy=False)
    b = np.asarray(b).reshape(-1, 4).astype(np.float64, copy=False)
    width = np.maximum(0, np.minimum(a[:, None, 2], b[:, 2]) -
                       np.maximum(a[:, None, 0], b[:, 0]))
    height = np.maximum(0, np.minimum(a[:, None, 3], b[:, 3]) -
                        np.maximum(a[:, None, 1], b[:, 1]))
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    common = width * height
    return common / np.maximum(area_a[:, None] + area_b - common, 1e-12)


def padded(raw, fold):
    return np.clip(raw.astype(np.int32) + margins(fold), 0, IMAGE_LIMIT)


def nms_fill(raw, order, initial, cut, k):
    chosen = list(initial)
    remaining = np.asarray(order)
    if chosen:
        remaining = remaining[~np.isin(remaining, chosen)]
        remaining = remaining[(overlap(raw[remaining], raw[chosen]) < cut).all(axis=1)]
    while len(remaining) and len(chosen) < k:
        i = remaining[0]
        chosen.append(int(i))
        remaining = remaining[overlap(raw[i], raw[remaining])[0] < cut]
    if len(chosen) < k:
        unused = [int(i) for i in order if i not in set(chosen)]
        chosen.extend(unused[:k-len(chosen)])
    return np.array(chosen, dtype=int)


def standard_lists(boxes, scores, k=20):
    order = np.argsort(-scores, kind='stable')
    result = {name: nms_fill(boxes, order, [], t, k) for name, t in HARD.items()}
    for name in ('soft_linear', 'soft_gaussian'):
        s = np.maximum(scores, 0).copy()
        ids = []
        for _ in range(k):
            i = int(np.argmax(s))
            ids.append(i)
            iou = overlap(boxes[i], boxes)[0]
            decay = np.where(iou > .50, 1-iou, 1.) if name == 'soft_linear' else np.exp(-iou**2 / .50)
            active = s >= 0
            s[active] *= decay[active]
            s[i] = -np.inf
        result[name] = np.asarray(ids)
    return result


def describe(raw, score):
    boxes = np.asarray(raw, dtype=float).reshape(60, 15, 4)
    score = np.asarray(score).reshape(60, 15)
    order = np.argsort(-score, axis=1, kind='stable')
    wins = np.arange(60)
    best = order[:, 0]
    anchors = boxes[wins, best]
    widths = anchors[:, 2:] - anchors[:, :2]
    centres = anchors[:, :2] + widths / 2
    low = np.maximum(boxes[:, :, :2], anchors[:, None, :2])
    high = np.minimum(boxes[:, :, 2:], anchors[:, None, 2:])
    common = np.maximum(0, high-low).prod(axis=2)
    area = (boxes[:, :, 2:]-boxes[:, :, :2]).prod(axis=2)
    iou = common / (widths.prod(axis=1)[:, None] + area - common)
    support = iou.reshape(60, 5, 3).max(axis=2)
    other = np.arange(5)[None, :] != (best // 3)[:, None]
    consensus = np.median(support[other].reshape(60, 4), axis=1)
    return np.column_stack((centres, np.log(widths), score[wins, best],
                            wins / 59, consensus)), order


@dataclass
class Vote:
    rank: int
    edges: np.ndarray
    weight: float


class Donors:
    def __init__(self, features, votes, prior):
        flat = features.reshape(-1, features.shape[-1])
        self.mean = flat.mean(axis=0)
        self.sd = flat.std(axis=0)
        self.sd[self.sd < 1e-8] = 1
        self.windows = (flat-self.mean) / self.sd
        self.squared = (self.windows ** 2).sum(axis=1)
        self.votes = votes
        self.prior = prior

    @classmethod
    def fit(cls, raw, targets, features, orders, indices, fold):
        votes = []
        for index in indices:
            windows = padded(raw[index], fold).reshape(60,15,4)
            gt = targets[index]
            local = [[] for _ in range(60)]
            values = overlap(windows.reshape(-1,4), gt).reshape(60,15,len(gt))
            ranks = orders[index]
            values = np.take_along_axis(values, ranks[:, :, None], axis=1)
            for column, target in enumerate(gt):
                best_rank = values[:, :, column].argmax(axis=1)
                owners = np.flatnonzero(values[np.arange(60), best_rank, column] >= .50)
                for j in owners:
                    rank = best_rank[j]
                    source = windows[j, ranks[j, rank]]
                    size = source[2:] - source[:2]
                    displacement = (target - np.tile(source[:2], 2)) / np.tile(size, 2)
                    local[j].append(Vote(int(rank), displacement, 1. / len(owners)))
            assert np.isclose(sum(v.weight for vs in local for v in vs),
                              (values.max(axis=(0,1)) >= .5).sum())
            votes.extend(local)
        return cls(features[indices], votes, np.concatenate([targets[i] for i in indices]))

    def transport(self, query_features, rank, boxes):
        query = (query_features-self.mean) / self.sd
        distance = (query**2).sum(axis=1)[:,None] + self.squared - 2*query @ self.windows.T
        distance = distance.reshape(60,-1,60)
        nearest = distance.argmin(axis=2)
        best = np.take_along_axis(distance, nearest[:, :, None], axis=2)[:, :, 0]
        pairs = np.argsort(best, axis=1, kind='stable')[:, :16]
        matched = pairs*60 + np.take_along_axis(nearest, pairs, axis=1)
        donor_targets, weight = [], []
        boxes = boxes.reshape(60,15,4)
        for win, neighbours in enumerate(matched):
            for donor in neighbours:
                for v in self.votes[donor]:
                    source = boxes[win, rank[win,v.rank]]
                    size = source[2:] - source[:2]
                    target = np.tile(source[:2],2) + v.edges*np.tile(size,2)
                    target = np.clip(target, 0, IMAGE_LIMIT)
                    if np.all(target[2:] > target[:2]):
                        donor_targets.append(target)
                        weight.append(v.weight/len(neighbours))
        return np.asarray(donor_targets).reshape(-1,4), np.asarray(weight)


def greedy(raw, score, hit, weights, k):
    order = np.argsort(-score,kind='stable')
    if not len(weights):
        return nms_fill(raw,order,[],.70,k)
    hit = hit[order]
    gain = hit @ weights
    remaining = np.ones(len(weights),dtype=bool)
    ids = []
    for _ in range(k):
        best = gain.max()
        if best <= 1e-12:
            break
        j = np.flatnonzero(gain >= best-1e-13)[0]
        ids.append(int(order[j]))
        removed = remaining & hit[j]
        remaining[removed] = False
        gain -= hit[:,removed] @ weights[removed]
        gain[j] = -np.inf
    return nms_fill(raw,order,ids,.70,k) if len(ids)<k else np.array(ids)


def infer(raw, scores, boxes, features, rank, donors, k=20):
    proxies, local_mass = donors.transport(features, rank, boxes)
    covers_training = overlap(boxes, donors.prior) >= .50
    covers_proxy = overlap(boxes, proxies) >= .50
    equal_prior = np.full(len(donors.prior), 1. / len(donors.prior))
    if len(proxies):
        local_mass /= local_mass.sum()
        equal_local = np.full(len(proxies), 1. / len(proxies))
        weights = np.r_[equal_prior, local_mass] / 2
        plain = np.r_[equal_prior, equal_local] / 2
    else:
        weights = plain = equal_prior
    combined = np.column_stack((covers_training, covers_proxy))
    out = {'target_prior': greedy(raw,scores,covers_training,equal_prior,k),
           'transport': greedy(raw,scores,covers_proxy,local_mass,k),
           'mixture': greedy(raw,scores,combined,weights,k),
           'undivided': greedy(raw,scores,combined,plain,k)}
    singleton = combined @ weights
    order = np.lexsort((np.arange(len(scores)), -scores, -singleton))
    out['singleton_nms'] = nms_fill(raw,order,[],.70,k)
    return out, len(proxies)
