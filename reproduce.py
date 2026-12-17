"""Recompute the quantitative results of the paper from the distributed candidate records."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'experiment'
ELAPSED = 'compute_all_new_controls_seconds'


def check_csv(expected, actual):
    with expected.open(newline='',encoding='utf-8-sig') as first, actual.open(newline='',encoding='utf-8-sig') as second:
        left, right = csv.DictReader(first), csv.DictReader(second)
        if left.fieldnames != right.fieldnames:
            raise ValueError(f'Column names differ in {expected.name}')
        for index, (a, b) in enumerate(zip(left, right, strict=True), start=2):
            for name in left.fieldnames:
                if name == ELAPSED or a[name] == b[name]:
                    continue
                try:
                    close = math.isclose(float(a[name]),float(b[name]),rel_tol=1e-11,abs_tol=1e-12)
                except ValueError:
                    close = False
                if not close:
                    raise ValueError(f'Difference in {expected.name}, row {index}, column {name}')


def check_result(expected, actual):
    if expected.suffix == '.csv':
        check_csv(expected,actual)
    elif expected.suffix == '.json':
        if json.loads(expected.read_text('utf8')) != json.loads(actual.read_text('utf8')):
            raise ValueError(f'Different calibration record: {expected.name}')
    elif expected.suffix == '.npz':
        with np.load(expected,allow_pickle=False) as a, np.load(actual,allow_pickle=False) as b:
            if set(a.files) != set(b.files) or any(not np.array_equal(a[k],b[k]) for k in a.files):
                raise ValueError(f'Different selections: {expected.name}')
    else:
        raise ValueError(f'Unrecognized result {expected.name}')


def main():
    subprocess.run([sys.executable,'-B',str(ROOT/'tools/replay.py'),*sys.argv[1:]],check=True)


if __name__ == '__main__':
    main()
