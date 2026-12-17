"""Verify the frozen supplement and run the chosen numerical checks in isolation."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def unpack(archive, target):
    expected = (ROOT / 'docs' / 'ESM_2.sha256').read_text(encoding='ascii').split()[0]
    with archive.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != expected:
        raise ValueError('The archive does not match the recorded SHA-256. No files extracted.')
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names):
            raise ValueError('Duplicate paths in archive.')
        items = dict()
        for line in z.read('MANIFEST.sha256').decode().splitlines():
            checksum, name = line.split('  ', 1)
            if name in items:
                raise ValueError('Duplicate manifest entry.')
            items[name] = checksum
        if set(items) | {'MANIFEST.sha256'} != set(names):
            raise ValueError('Archive manifest differs from content.')
        for name, hexdigest in items.items():
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
                raise ValueError('Unsafe file name.')
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != hexdigest:
                raise ValueError('Invalid data in '+name)
            dest = target / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        (target/'MANIFEST.sha256').write_bytes(z.read('MANIFEST.sha256'))
    checked = 0
    for name in (ROOT / 'docs' / 'source-paths.txt').read_text(encoding='utf-8').splitlines():
        if (ROOT/name).read_bytes() != (target/name).read_bytes():
            raise ValueError('The source differs from the frozen version: '+name)
        checked += 1
    print(f'Integrity verified for {len(items)} files, including {checked} shared source files.',flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--workdir', type=Path, help='New external directory in which to retain the verified inputs and results')
    p.add_argument('--run', choices=['verify','original','reuse','all'], default='verify')
    a = p.parse_args()
    if sys.version_info < (3, 11) or not __debug__:
        p.error('Use Python 3.11 or later with assertions enabled.')
    if a.workdir and (a.workdir.exists() or a.workdir.resolve().is_relative_to(ROOT)):
        p.error('Choose an unused directory outside the Git checkout.')
    with tempfile.TemporaryDirectory(prefix='card-') as name:
        work = a.workdir.resolve() if a.workdir else Path(name)
        unpack(a.archive.resolve(), work)
        for key, script in [('original', 'reproduce.py'), ('reuse', 'reuse/run.py')]:
            if a.run in (key,'all'):
                subprocess.run([sys.executable,'-Bu',script],cwd=work,check=True,
                               env={**os.environ,'OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})

if __name__ == '__main__':
    main()
