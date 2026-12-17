"""Read the individual observation files and prepare an isolated calculation tree."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT.parent / 'records'


def configure(location):
    global RECORDS
    RECORDS = location.resolve()


def fingerprint(name):
    lines = (ROOT/'records/SHA256SUMS').read_text(encoding='ascii').splitlines()
    return {f:d for d,f in (line.split('  ',1) for line in lines)}[name]


def verify():
    index = {}
    manifest = ROOT / 'records/SHA256SUMS'
    if not RECORDS.is_dir():
        raise FileNotFoundError('The 88 numerical files are separate. Use --records PATH or --run videos.')
    for line in manifest.read_text(encoding='ascii').splitlines():
        digest, name = line.split('  ', 1)
        if name in index or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError(f'Invalid index entry: {name}')
        index[name] = digest
    present = {p.relative_to(RECORDS).as_posix() for p in RECORDS.rglob('*') if p.is_file()}
    if set(index) != present:
        raise ValueError(f'Unexpected or missing record(s): {sorted(set(index) ^ present)}')
    for name, digest in index.items():
        path = RECORDS / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed record: {name}')
    print(f'PASS. Verified {len(index)} record files.', flush=True)


def emit(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(value, separators=(',', ':')) + '\n', encoding='utf8', newline='\n')


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RECORDS/src, dest)


def road(work):
    import numpy as np
    # The NPZ files used by the numerical kernels exist only in the working directory.
    def array(file):
        return np.load(file, allow_pickle=False)
    card = RECORDS / 'card'
    exp = work / 'experiment'
    dest = exp / 'inputs'
    dest.mkdir(exist_ok=True)
    with (card / 'pairs.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    regions = array(card / 'reference_regions.npy')
    offsets = np.cumsum([0]+[int(r['regions']) for r in rows])
    assert len(rows) == 709 and offsets[-1] == len(regions) == 849
    groups = [r['panel'] for r in rows]
    batch = []
    start = 0
    for name, part in itertools.groupby(groups):
        stop = start + len(list(part))
        for left in range(start, stop, 64):
            batch.append((card/name, f'{left:03d}_{min(stop, left+64):03d}'))
        start = stop
    def stack(field):
        return np.concatenate([array(d/(field+'_'+key+'.npy')) for d, key in batch])
    boxes, scores = stack('boxes'), stack('scores')
    assert boxes.shape == (709,900,4) and scores.shape == (709,900)
    np.savez(dest/'candidate_banks.npz', boxes=boxes, scores=scores, offsets=offsets,
             keys=[r['key'] for r in rows], groups=groups, gt=regions,
             seq=[r['sequence'] for r in rows], folds=[int(r['fold']) for r in rows])
    copy('card/windows.npy',dest/'windows.npy')
    copy('card/pairs.csv',dest/'pairs.csv')
    copy('card/control_iou.csv',dest/'control_iou.csv')
    for name in ['transfer_design.json','window_response_design.json']:
        copy(card/name, exp/name)
    potholes = RECORDS / 'potholes'
    ext = exp/'external'
    for name in ['geometry','candidates','disparity','selective']:
        fields = {p.stem:array(p) for p in (potholes/name).glob('*.npy')}
        np.savez(ext/f'fan_{name}.npz', **fields)
    for path in potholes.glob('*.json'):
        copy(path,ext/path.name)


def precision(work):
    inp = work/'experiment/precision_inputs'
    for file in (RECORDS/'mixed').glob('*.json'):
        if file.name not in ('overlap_0.json','direct_decisions.json'):
            copy(file, inp/file.name)
    # Recover the coarser records from exact integer intersections, with half-up rounding.
    for scale in [10,100]:
        packet = json.loads((inp/'overlap_0.json').read_bytes())
        packet['scale'] = scale
        for frame in packet['frames']:
            areas = [(x2-x1)*(y2-y1) for x1,y1,x2,y2 in frame['anchors']]
            for t in frame['targets']:
                values = []
                for i,area in zip(t['values'],areas,strict=True):
                    union = area + t['area'] - i
                    values.append((2*scale*i+union)//(2*union))
                t['values'] = values
        emit(inp/f'overlap_{scale}.json',packet)


def timings(work):
    root = RECORDS/'timing'
    for name in ('v2','average','access','reuse'):
        shutil.copytree(root/name,work/name,dirs_exist_ok=True)
    dest = work/'v2/scaling/individual.csv'
    with dest.open('w',encoding='utf8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        header = None
        for p in sorted((root/'individual').glob('*.csv')):
            with p.open(encoding='utf8',newline='') as f:
                inputs = csv.reader(f)
                first = next(inputs)
                if header is None:
                    header = first
                    writer.writerow(header)
                assert first == header
                writer.writerows(inputs)
    copy('checks/milp_witnesses.json', work/'v2/milp_witnesses.json')


def prepare(work, cache, download, videos=False):
    from video_sources import rebuild
    if not videos:
        verify()
    work.mkdir(parents=True,exist_ok=False)
    for directory in ['experiment','average','curator','v2','verification','access','access_example','reuse','tools']:
        shutil.copytree(ROOT/directory, work/directory,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc','.DS_Store'))
    for script in ROOT.glob('*.py'):
        shutil.copyfile(script, work/script.name)
    for directory in ['tables','figures','experiment/results','curator/results']:
        (work/directory).mkdir()
    shutil.copyfile(ROOT/'docs/output-sha256.json',work/'output-sha256.json')
    shutil.copyfile(ROOT/'docs/rows-sha256.json',work/'rows-sha256.json')
    if videos:
        rebuild(work,cache,download,True)
        return
    copy('checks/shared_rectangle.json', work/'experiment/examples/shared_rectangle.json')
    road(work)
    rebuild(work,cache,download)
    precision(work)
    timings(work)
