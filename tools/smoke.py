"""Run the small-grid and projection checks without benchmark data or downloads."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / 'reuse'

def main():
    if not __debug__:
        raise SystemExit('Run with assertions enabled.')
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        for key in ('pairs', 'triple', 'sweep'):
            subprocess.run([os.environ.get('CXX', 'g++'), '-O2', '-std=c++17',
                            str(src / (key + '.cpp')), '-o', str(out / key)], check=True)
        for script, args in [('small', [str(out)]), ('projections', [])]:
            subprocess.run([sys.executable, '-B', str(src / (script + '.py')), *args],
                           cwd=out, check=True)

if __name__ == '__main__':
    main()
