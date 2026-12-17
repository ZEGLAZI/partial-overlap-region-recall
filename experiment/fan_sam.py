"""Rebuild the public-series SAM 2.1 banks in full precision on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
import cv2
import numpy as np
import torch
from torch.nn import functional as F
import ultralytics
from ultralytics.models.sam.build import build_sam2_t

from fan_geometry import HEIGHT, WIDTH, ROOT, core, image

WEIGHTS_SHA = '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69'
HEAD_SHA = 'ac091779f417b5827558bc3805518086f40a2b3441d226fd443956625f0cec13'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def head_scores(model, features):
    x = np.asarray(features, np.float64).reshape(-1, 38)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite input to the frozen B1 model.')
    nt, bound = model['value'].shape
    trees = np.arange(nt)[None, :]
    rows = np.arange(len(x))[:, None]
    nodes = np.zeros((len(x), nt), np.int32)
    for _ in range(bound + 1):
        coords = trees, nodes
        leaf = model['is_leaf'][coords]
        if leaf.all():
            break
        f = np.where(leaf, 0, model['feature_idx'][coords])
        left = x[rows, f] <= model['num_threshold'][coords]
        nodes = np.where(leaf, nodes, np.where(left, model['left'][coords], model['right'][coords]))
    else:
        raise RuntimeError('Invalid frozen B1 tree.')
    score = np.full(len(x), float(model['init']))
    for v in model['value'][trees, nodes].T:
        score += v
    return score.reshape(features.shape[:-1])


@torch.inference_mode()
def embedding(model, rgb):
    im = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float() / 255
    im = F.interpolate(im, size=(1024, 1024), mode='bilinear', align_corners=False, antialias=True)
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]
    sd = torch.tensor([.229, .224, .225])[None, :, None, None]
    backbone = model.forward_image((im - mean) / sd)
    _, feat, _, sizes = model._prepare_backbone_features(backbone)
    if model.directly_add_no_mem_embed:
        feat[-1] = feat[-1] + model.no_mem_embed
    levels = [v.permute(1, 2, 0).reshape(1, -1, *s) for v, s in zip(feat, sizes)]
    return levels[-1], levels[:-1]


@torch.inference_mode()
def decode(model, emb, points):
    pos = np.asarray(points, np.float32) * np.array([1024/WIDTH, 1024/HEIGHT], dtype=np.float32)
    coords = torch.from_numpy(pos)[:, None]
    labels = torch.ones(coords.shape[:2], dtype=torch.int32)
    sparse, dense = model.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
    logits, conf, _, _ = model.sam_mask_decoder(
        image_embeddings=emb[0], image_pe=model.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
        multimask_output=True, repeat_image=len(points) > 1, high_res_features=emb[1])
    assert tuple(logits.shape[:2]) == (len(points), 3) and tuple(conf.shape) == (len(points), 3)
    return logits.numpy(), conf.numpy()


def descriptors(logit, rect):
    # Bilinear half-pixel resizing and the zero logit threshold define the native CPU variant.
    full = (cv2.resize(logit, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
    if cv2.countNonZero(full) < 4:
        x1, y1, x2, y2 = rect
        full.fill(0)
        full[y1:y2, x1:x2] = 1
        box = rect
    else:
        x, y, w, h = cv2.boundingRect(full)
        box = (x, y, x + w, y + h)
    small = cv2.resize(full, (64, 64), interpolation=cv2.INTER_NEAREST)
    return box, small


def bank(model, head, rgb, windows, prompts, chunk, check=False):
    start = time.perf_counter()
    emb = embedding(model, rgb)
    encoder_time = time.perf_counter() - start
    points = prompts.reshape(-1, 2)
    n = len(windows)
    boxes = np.empty((n * 5, 3, 4), dtype=np.int16)
    small = np.empty((n * 5, 3, 64, 64), dtype=np.uint8)
    conf = np.empty((n * 5, 3), dtype=np.float32)
    for lo in range(0, len(points), chunk):
        logits, values = decode(model, emb, points[lo:lo + chunk])
        if check and lo == 0:
            solo, score = decode(model, emb, points[:1])
            if not np.allclose(values[:1], score, atol=1e-4) or np.mean((logits[:1] > 0) != (solo > 0)) > 1e-4:
                raise ValueError('Batched and singleton prompt scores or masks disagree.')
        conf[lo:lo + len(values)] = values
        for j, prompt_logits in enumerate(logits, lo):
            for k, mask in enumerate(prompt_logits):
                boxes[j, k], small[j, k] = descriptors(mask, windows[j // 5])
    boxes = boxes.reshape(n, 5, 3, 4)
    small = small.reshape(n, 5, 3, 64, 64)
    conf = conf.reshape(n, 5, 3)
    features = np.array([core.e53_feature_matrix(w, b, q, m)[0]['F_FULL']
                         for w, b, q, m in zip(windows, boxes, conf, small)], dtype=np.float32)
    scores = head_scores(head, features)
    return boxes.reshape(-1, 4), scores.ravel(), encoder_time, time.perf_counter() - start


def generate(args):
    if sha(args.weights) != WEIGHTS_SHA or sha(ROOT/'external/fan_b1_head.npz') != HEAD_SHA:
        raise ValueError('Checkpoint mismatch.')
    torch.manual_seed(53053)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model = build_sam2_t(str(args.weights)).eval().requires_grad_(False)
    head = dict(np.load(ROOT/'external/fan_b1_head.npz', allow_pickle=False))
    data = dict(np.load(ROOT/'external/fan_geometry.npz', allow_pickle=False))
    blobs = json.loads((ROOT/'external/fan_rgb_blobs.json').read_text('utf8'))['hashes']
    args.out.mkdir(parents=True, exist_ok=True)
    signature = dict(weights=WEIGHTS_SHA, head=HEAD_SHA, geometry=sha(ROOT/'external/fan_geometry.npz'),
                     program=sha(Path(__file__)), torch=torch.__version__, opencv=cv2.__version__,
                     ultralytics=ultralytics.__version__, numpy=np.__version__, chunk=args.chunk,
                     threads=args.threads, device='cpu', dtype='float32')
    version = json.dumps(signature, sort_keys=True)
    for i, (s, n) in enumerate(zip(data['series'], data['frame'])):
        if not args.first <= i + 1 <= args.last:
            continue
        tag = f'dataset{s}_{n:02d}'
        file = args.out/(tag+'.npz')
        if file.exists():
            with np.load(file, allow_pickle=False) as rec:
                if str(rec['signature']) != version or str(rec['key']) != tag:
                    raise ValueError(f'Incompatible checkpoint {file.name}.')
            continue
        raw = image(args.source, f'dataset{s}/rgb/{n:02d}', blobs)
        assert np.array_equal(data['native_wh'][i], raw.shape[1::-1])
        rgb = cv2.cvtColor(cv2.resize(raw, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        boxes, scores, enc, total = bank(model, head, rgb, data['windows'][i], data['points'][i],
                                         args.chunk, check=i == 0)
        assert boxes.shape == (900, 4) and scores.shape == (900,) and np.all(np.isfinite(scores))
        tmp = file.with_suffix('.partial.npz')
        np.savez_compressed(tmp, key=tag, boxes=boxes, scores=scores, encoder_seconds=enc,
                            seconds=total, signature=version)
        tmp.replace(file)
        print(f'{tag}  {i+1}/67  {total:.1f} s', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--chunk', type=int, default=8)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--first', type=int, default=1)
    p.add_argument('--last', type=int, default=67)
    generate(p.parse_args())
