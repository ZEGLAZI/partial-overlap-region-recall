"""Fit window success on B1, then replay fixed-budget schedules on recorded boxes."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for setting in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[setting] = '1'

import numpy as np

from acquisition import Support, facility
from analyse import csv_out
from external_direct import Panel, merge_current
from selection import overlap, padded
from transfer import fit_records, select, write_ids


ROOT = Path(__file__).resolve().parent
METHODS = ('stereo', 'joint', 'direct', 'dpp_intersection', 'dpp_direct', 'mmr_intersection', 'response_single',
           'mmr_response', 'response_joint', 'all60')


def features(windows, targets):
    """Return one feature vector per query window and source-region rectangle."""
    windows = np.asarray(windows, dtype=float)
    targets = np.asarray(targets, dtype=float)
    ws = windows[:, 2:] - windows[:, :2]
    ts = targets[:, 2:] - targets[:, :2]
    if len(windows) != 60 or np.any(ws <= 0) or np.any(ts <= 0):
        raise ValueError('Expected sixty positive-area windows and valid targets.')
    low = np.maximum(windows[:, None, :2], targets[None, :, :2])
    high = np.minimum(windows[:, None, 2:], targets[None, :, 2:])
    intersection = np.prod(np.maximum(high - low, 0), axis=-1)
    wa = np.prod(ws, axis=1)[:, None]
    ta = np.prod(ts, axis=1)[None, :]
    iou = intersection / (wa + ta - intersection)
    fw, ft = intersection / wa, intersection / ta
    centres_w = windows[:, :2] + ws / 2
    centres_t = targets[:, :2] + ts / 2
    shift = np.minimum(4, 2 * abs(centres_w[:, None] - centres_t) / (ws[:, None] + ts))
    size = abs(np.log(ws[:, None] / ts))
    rank = np.broadcast_to(np.arange(60)[:, None] / 59, iou.shape)
    return np.stack((rank, iou, fw, ft, shift[..., 0], shift[..., 1], size[..., 0],
                     size[..., 1], rank * iou, rank * fw, rank * ft), axis=-1)


def logistic(x):
    return np.exp(-np.logaddexp(0.0, -x))


class WindowResponse:
    def __init__(self, fit):
        w, g = fit['train_rect'], fit['train_gt']
        self.targets = g
        self.intersection = Support([b[m] for b, m in zip(w, fit['train_close'])])
        x = np.concatenate([features(a, b[None])[:, 0] for a, b in zip(w, g)])
        y = fit['train_hit'].reshape(-1).astype(float)
        self.mean, self.sd = x.mean(axis=0), x.std(axis=0)
        self.sd[self.sd < 1e-12] = 1
        x = np.column_stack((np.ones(len(x)), (x - self.mean) / self.sd))
        ridge = np.ones(x.shape[1])
        ridge[0] = 0
        beta = np.zeros(x.shape[1])
        beta[0] = np.log(y.mean() / (1 - y.mean()))

        def loss(b):
            scores = x @ b
            return (np.logaddexp(0.0, scores) - y * scores).sum() + (ridge * b**2).sum() / 2

        for iteration in range(60):
            prob = logistic(x @ beta)
            grad = x.T @ (prob - y) + ridge * beta
            if np.max(abs(grad)) / len(y) < 1e-9:
                break
            hessian = x.T @ ((prob * (1 - prob))[:, None] * x) + np.diag(ridge)
            step = np.linalg.solve(hessian, grad)
            old = loss(beta)
            scale = 1.0
            while loss(beta - scale * step) > old + 1e-11:
                scale *= .5
                if scale < 1e-8:
                    raise ArithmeticError('Newton line search did not converge.')
            beta -= scale * step
        else:
            raise ArithmeticError('Window response fit did not converge.')
        self.beta = beta
        self.diagnostics = dict(observations=len(y), successes=int(y.sum()), iterations=iteration,
                                gradient_per_observation=float(np.max(abs(grad)) / len(y)))

    def order(self, windows):
        descriptor = (features(windows, self.targets) - self.mean) / self.sd
        p = logistic(descriptor @ self.beta[1:] + self.beta[0])
        support = self.intersection.similarity(windows)
        redundant = overlap(windows, windows)
        index = np.arange(60)
        direct = overlap(windows, self.targets)
        return dict(stereo=index, joint=facility(support), direct=facility(direct),
                    dpp_intersection=dpp(support.sum(axis=1), redundant),
                    dpp_direct=dpp(direct.sum(axis=1), redundant),
                    mmr_intersection=mmr(support.mean(axis=1), redundant),
                    response_single=np.argsort(-p.mean(axis=1), kind='stable'),
                    mmr_response=mmr(p.mean(axis=1), redundant), response_joint=facility(p),
                    all60=index)


def mmr(quality, redundancy, theta=.75):
    """CPMC maximum marginal relevance, evaluated on pre-segmentation rectangles."""
    used = np.zeros(len(quality), dtype=bool)
    max_iou = np.zeros(len(quality))
    result = []
    for _ in range(len(quality)):
        scores = theta * quality - (1 - theta) * max_iou
        scores[used] = -np.inf
        i = int(np.argmax(scores))
        result.append(i)
        used[i] = True
        max_iou = np.maximum(max_iou, redundancy[i])
    return np.array(result)


def dpp(quality, redundancy):
    """Greedy fixed-size spatial determinant selection, with one category."""
    q = np.maximum(quality / max(quality.max(), 1e-12), 1e-12)
    scale = np.sqrt(q)
    kernel = scale[:, None] * (redundancy + 1e-8 * np.eye(len(q))) * scale[None, :]
    residual = np.diag(kernel).copy()
    factors = np.zeros_like(kernel)
    order = []
    for k in range(len(q)):
        i = int(np.argmax(residual))
        pivot = residual[i]
        if pivot <= 0:
            raise ArithmeticError('Nonpositive regularized DPP pivot.')
        order.append(i)
        correction = factors[:k, i] @ factors[:k]
        factors[k] = (kernel[i] - correction) / np.sqrt(pivot)
        residual -= factors[k] ** 2
        residual[i] = -np.inf
    return np.array(order)


def inputs():
    with np.load(ROOT / 'inputs/candidate_banks.npz', allow_pickle=False) as b:
        boxes, scores, keys, seq, groups, folds, gt, ptr = (
            b[k] for k in ('boxes', 'scores', 'keys', 'seq', 'groups', 'folds', 'gt', 'offsets'))
    annotations = [gt[a:b] for a, b in zip(ptr[:-1], ptr[1:])]
    with np.load(ROOT / 'inputs/coarse_windows.npz', allow_pickle=False) as f:
        assert np.array_equal(f['keys'], keys[:613])
        rectangles = dict(zip(keys[:613], f['windows']))
    panel = Panel()
    extra, _ = merge_current(panel, [ROOT / 'external/CARD_Validation_96_Resultats.zip'])
    assert len(extra) == 96 and not set(rectangles).intersection(extra)
    rectangles.update(extra)
    assert set(rectangles) == set(keys)
    windows = np.array([rectangles[k] for k in keys])
    return boxes, scores, keys, seq, groups, folds, annotations, windows


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    boxes, scores, keys, seq, groups, folds, gt, windows = inputs()
    rows, records, fitted = [], [], {}
    for fold in (0, 1, 2, 3, 4, -1):
        train = np.flatnonzero((groups == 'B1') & ((folds != fold) if fold >= 0 else True))
        test = np.flatnonzero(((groups == 'B1') & (folds == fold)) if fold >= 0 else groups != 'B1')
        assert not set(seq[test]).intersection(seq[train])
        model = WindowResponse(fit_records(train, windows, boxes, gt, fold))
        fitted[str(fold)] = model.diagnostics
        for i in test:
            orders = model.order(windows[i])
            assert tuple(orders) == METHODS
            choices = {}
            for name, order in orders.items():
                assert np.array_equal(np.sort(order), np.arange(60))
                w = order[:60 if name == 'all60' else 30]
                chosen = select(boxes[i], scores[i], w)
                assert len(set(chosen)) == 20 and set(chosen // 15) <= set(w)
                choices[name] = chosen
                records.append((str(keys[i]), name, w, chosen))
            # Query labels appear only after every method has committed its output.
            iou = overlap(padded(boxes[i], fold), gt[i])
            hits = {m: iou[c].max(axis=0) for m, c in choices.items()}
            for j in range(len(gt[i])):
                rows.append(dict(group=str(groups[i]), seq=str(seq[i]), key=str(keys[i]), gt=j,
                                 **{m: float(v[j]) for m, v in hits.items()}))
        print('Fold', fold, 'training pairs', len(train), 'evaluation pairs', len(test), flush=True)
    assert len(rows) == 849 and len(records) == 709 * len(METHODS)
    csv_out(dest / 'response_regions.csv', rows)
    write_ids(dest / 'response_ids.npz', records)
    # Store only integer diagnostics in the cross-platform replay check.
    design = hashlib.sha256((ROOT / 'window_response_design.json').read_bytes()).hexdigest()
    counts = {k: {n: v for n, v in d.items() if n in ('observations', 'successes')} for k, d in fitted.items()}
    (dest / 'response_fit.json').write_text(json.dumps(dict(design=design, training=counts), indent=2)+'\n', 'utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    run(parser.parse_args().out)
