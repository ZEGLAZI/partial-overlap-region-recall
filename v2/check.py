"""Verify the additional video, geometric, cost and timing tables from the released files."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import block_check
import comparisons
import exchange
import grid_controls
import scaling
import table_rows

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def identical(actual,expected):
    if actual.read_text('utf8') != expected.read_text('utf8'):
        raise ValueError(f'File mismatch for {expected.name}')

def compare_trees(actual,reference):
    assert {p.name for p in actual.iterdir()}=={p.name for p in reference.iterdir()}
    for path in actual.iterdir():
        identical(path,reference/path.name)

def external_solve(where):
    where.mkdir()
    for module in ('precision_evaluate','precision_geometry','rectangle_geometry','paired_rectangles'):
        name=module+'.py'
        shutil.copyfile(ROOT/'experiment'/name,where/name)
    shutil.copyfile(HERE/'mot15_full/packet.json',where/'packet.json')
    subprocess.run([sys.executable,'-B','precision_evaluate.py','packet.json','result.json','--workers','2'],
                   cwd=where,check=True)
    answer=where/'result.json'
    assert json.loads(answer.read_text('utf8'))==json.loads((HERE/'mot15_full/witnesses.json').read_text('utf8'))
    return answer

def check_shape_grid():
    cases=dict(scaling.designs())
    with (HERE/'scaling/factorial.csv').open(encoding='ascii',newline='') as f:
        ref=list(csv.DictReader(f))
    for key,case in cases.items():
        found=grid_controls.sweep(*case)
        grid_controls.validate(*case,found)
        mask=sum(1<<int(i) for i in found)
        rows=[r for r in ref if tuple(int(r[k]) for k in ('template','width','min_side','shapes','anchors'))==key]
        assert len(rows)==3 and all(int(r['mask'])==mask for r in rows)

def main(args):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    grid_controls.small_check()
    grid_controls.check_milp_archive()
    check_shape_grid()
    with tempfile.TemporaryDirectory() as loc:
        tmp=Path(loc)
        answers=external_solve(tmp/'public')
        comparisons.run(tmp/'results',answers)
        compare_trees(tmp/'results',HERE/'results')
        exchange.exchange(tmp/'exchange_results.csv')
        identical(tmp/'exchange_results.csv',HERE/'exchange_results.csv')
        table_rows.generate(tmp/'tables')
        compare_trees(tmp/'tables',HERE/'tables')
        if args.engine:
            block_check.verify(args.engine,tmp/'blocks.csv',args.runtime)
            identical(tmp/'blocks.csv',HERE/'block_results.csv')
    print('PASS. Common-target bounds, extra records, query counts, exchanges, solver controls and numeric tables.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine',type=Path)
    parser.add_argument('--runtime')
    main(parser.parse_args())
