"""Recompute the quantitative results of the paper from the distributed candidate records."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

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
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise RuntimeError('Run Python without optimization so all scientific checks are active.')
    inventory = json.loads((EXP/'external/fan_input_sha256.json').read_text('utf8'))
    for name,digest in inventory.items():
        if hashlib.sha256((EXP/'external'/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed public-series input: {name}')
    env = os.environ.copy()
    for setting in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        env[setting] = '1'
    def run(script,*args):
        print(f'\nRunning {script.name}',flush=True)
        subprocess.run([sys.executable,'-B',str(script),*map(str,args)],cwd=ROOT,env=env,check=True)
    run(ROOT/'check_tables.py')
    run(ROOT/'verification'/'edge_cases.py')
    with tempfile.TemporaryDirectory(prefix='card_replay_') as name:
        generated = Path(name)
        results, tables = generated/'results', generated/'tables'
        results.mkdir()
        tables.mkdir()
        run(EXP/'historical.py','--out',results)
        run(EXP/'list_oracle.py','--out',results)
        run(EXP/'run_lists.py','both','--out',results)
        run(EXP/'analyse.py','--out',results,'--tables',tables)
        run(EXP/'acquisition.py','both','--out',results)
        run(EXP/'acquisition_tables.py','--out',results,'--tables',tables)
        run(EXP/'support_ablation.py','--out',results,'--tables',tables)
        run(EXP/'transfer.py','--out',results)
        run(EXP/'transfer_tables.py','--out',results,'--tables',tables)
        archive = EXP/'external'/'CARD_Validation_96_Resultats.zip'
        run(EXP/'verify_external.py',archive)
        run(EXP/'archive_geometry.py')
        run(EXP/'external_direct.py','--out',results,'--tables',tables,'--archive',archive)
        run(EXP/'external_tables.py','--out',results,'--tables',tables,'--archive',archive)
        run(EXP/'window_response.py','--out',results)
        run(EXP/'response_tables.py','--out',results,'--tables',tables)
        run(EXP/'fan_evaluate.py','--out',results,'--tables',tables)
        run(EXP/'prefix_schedule.py','--out',results,'--tables',tables)
        run(EXP/'overlap_bounds.py','--out',results,'--tables',tables)
        run(EXP/'rectangle_bounds.py','--out',results,'--tables',tables)
        run(EXP/'area_only_control.py','--out',results)
        for script in ('joint_cells.py','anchor_prefixes.py','prompt_controls.py','other_readouts.py','ivc_summaries.py',
                       'paired_ranking.py','ranking_sensitivity.py','record_examples.py','cell_workload.py'):
            run(EXP/script,'--out',results,'--tables',tables)
        run(EXP/'fan_timing_table.py','--out',results,'--tables',tables)
        run(EXP/'precision_checks.py')
        for scale in (0,100,10):
            run(EXP/'precision_evaluate.py',EXP/'precision_inputs'/f'overlap_{scale}.json',
                results/f'witnesses_{scale}.json','--workers',2)
        run(EXP/'precision_summary.py',results,'--out',results,'--tables',tables)
        expected = EXP/'results'
        if {p.name for p in expected.iterdir()} != {p.name for p in results.iterdir()}:
            raise ValueError('Different sets of result files')
        for archived in sorted(expected.iterdir()):
            check_result(archived,results/archived.name)
        fragments = {p.name for p in (ROOT/'tables').glob('decision_*.tex')}
        if fragments != {p.name for p in tables.iterdir()}:
            raise ValueError('Missing or extra decision table')
        for table in sorted(fragments):
            if (ROOT/'tables'/table).read_text('utf8') != (tables/table).read_text('utf8'):
                raise ValueError(f'Changed values in {table}')
        print(f'\nPASS. Reproduced {len(fragments)} decision table fragments and {len(list(expected.iterdir()))} result files.')
        print('Region comparisons, selected window and box identities, and exact labelled lists match the distributed records.')
    run(ROOT/'curator'/'verify_new.py')
    run(ROOT/'v2'/'check.py')
    run(ROOT/'average'/'check.py')
    run(ROOT/'access'/'check.py')
    run(ROOT/'access_example'/'check.py')


if __name__ == '__main__':
    main()
