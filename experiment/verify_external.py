"""Verify the frozen rank controls or independently replay a returned external-panel archive."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import tempfile
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'external'))
sys.path.insert(0, str(HERE.parent))
from evaluate import Panel, sha
from geometry_run import from_checkpoint
from reproduce import check_result


def verify_archive(filename, panel):
    external = HERE / 'external'
    bundle = [external / n for n in ('manifest.json','external_records.npz','historic_core.py','geometry_run.py','evaluate.py')]
    bundle.extend(HERE / n for n in ('selection.py','acquisition.py','analyse.py','transfer.py','transfer_design.json'))
    fingerprint = hashlib.sha256(''.join(sha(f) for f in bundle).encode()).hexdigest()
    outputs = ('regions.csv','frames.csv','identities.npz','contrasts.csv','by_sequence.csv')
    with zipfile.ZipFile(filename) as archive, tempfile.TemporaryDirectory(prefix='card_panel_check_') as temporary:
        root = Path(temporary)
        def read(name, limit):
            info = archive.getinfo(name)
            if info.file_size > limit:
                raise ValueError(f'Unexpected file size for {name}')
            return archive.read(info)
        status = json.loads(read('status.json', 100000))
        groups = set(panel.spec['expected'])
        assert status['expected'] == panel.spec['expected'] and status['specification'] == fingerprint
        assert status['sources'] == panel.spec['revisions'] and status['reference_environment'] == panel.spec['reference_environment']
        assert status['complete'] and status['processed_pairs'] == 96 and set(status['complete_panels']) == groups
        assert status['anchor_match'] == {f['dataset']: True for f in panel.frames[:4]}
        assert set(status['versions']) == {'numpy','opencv','scipy'} and not status['errors']
        assert set(status['window_sha256']) == {f['key'] for f in panel.frames}
        members = {'status.json', *('windows/'+f['key']+'.npz' for f in panel.frames)}
        members.update(group+'/'+name for group in groups for name in outputs)
        assert sorted(archive.namelist()) == sorted(members)
        window_map = {}
        for i, frame in enumerate(panel.frames):
            key = frame['key']
            content = read('windows/'+key+'.npz', 12000)
            signature = hashlib.sha256(json.dumps([fingerprint,key,frame['hashes'],status['versions']],sort_keys=True).encode()).hexdigest()
            assert hashlib.sha256(content).hexdigest() == status['window_sha256'][key]
            window_map[i] = from_checkpoint(content, signature)
            if i < 4:
                assert np.array_equal(window_map[i],panel.data['anchor_windows'][i])
        for group in sorted(groups):
            generated = root / 'replay' / group
            recorded = root / 'reported' / group
            recorded.mkdir(parents=True)
            panel.evaluate(group, window_map, generated)
            for name in outputs:
                path = recorded / name
                path.write_bytes(read(group+'/'+name, 8_000_000))
                check_result(path, generated/name)
        print('Verified 100 geometry records including four anchors, both full panels, all decisions and output tables.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',nargs='?',type=Path,help='Complete result ZIP produced by the one-cell notebook')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without Python optimization so that verification remains active.')
    panel = Panel()
    panel.check_known()
    expected = panel.spec['expected']
    for group, (count, regions, sequences) in expected.items():
        indices = np.flatnonzero(panel.data['groups'] == group)
        assert len(indices) == count and sum(len(panel.labels[i]) for i in indices) == regions
        assert len(set(panel.data['seq'][indices])) == sequences
    gps = [f['gps_distance_m'] for f in panel.frames if f['group'] == 'E4E68']
    assert min(gps) == 256.4 and max(gps) == 1581.0
    if args.archive is not None:
        verify_archive(args.archive,panel)


if __name__ == '__main__':
    main()
