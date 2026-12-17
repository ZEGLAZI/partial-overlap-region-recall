"""Reproduce the region-recall calculations from numerical records and pinned sources."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

from inputs import ROOT, prepare, verify, configure, RECORDS


def verify_results(work, mode):
    checks = json.loads((work/'output-sha256.json').read_text(encoding='ascii'))
    verified = 0
    for name, digest in checks.items():
        video = name.startswith('reuse/')
        if mode=='videos' and not (video or name in ('curator/results/sequences.csv',
                  'v2/results/policies.csv','v2/results/randomized.csv','v2/results/replicates.csv','v2/results/scopes.csv')):
            continue
        if (mode == 'reuse' and not video) or (mode == 'original' and video):
            continue
        data = (work/name).read_bytes()
        if name.endswith('.tex'):
            data = data.replace(b'\r\n',b'\n')
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Unexpected numerical output: {name}')
        verified += 1
    print(f'PASS. Verified {verified} reference output digests.', flush=True)


def run(work, mode):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    def job(script,*args):
        print('Running',script,*args,flush=True)
        subprocess.run([sys.executable,'-Bu',script,*args], cwd=work,env=env,check=True)
    if mode in ('videos','reuse'):
        job('average/rebuild.py','--videos')
        job('curator/verify_new.py')
        job('experiment/precision_evaluate.py','v2/mot15_full/packet.json','v2/mot15_full/witnesses.json','--workers','2')
        job('average/video_checks.py')
        job('v2/comparisons.py','v2/results','--videos')
        job('v2/video_effort.py')
        job('reuse/run.py',*(['--videos'] if mode=='videos' else []))
        verify_results(work,mode)
        job('tools/export_tables.py','--videos')
        return
    job('average/rebuild.py')
    if mode in ('original','all'):
        job('verification/edge_cases.py')
        dest = 'experiment/results'
        job('experiment/window_response.py','--out',dest)
        for script in ('response_tables','fan_evaluate','prefix_schedule','overlap_bounds',
                       'rectangle_bounds','area_only_control','joint_cells','anchor_prefixes',
                       'other_readouts','paired_ranking','ranking_sensitivity','record_examples'):
            job(f'experiment/{script}.py','--out',dest,*([] if script=='area_only_control' else ['--tables','tables']))
        job('experiment/precision_checks.py')
        for scale in (0,100,10):
            job('experiment/precision_evaluate.py',f'experiment/precision_inputs/overlap_{scale}.json',
                f'{dest}/witnesses_{scale}.json','--workers','2')
        job('experiment/precision_summary.py',dest,'--out',dest,'--tables','tables')
        job('curator/verify_new.py')
        job('v2/check.py')
        job('average/check.py')
        job('access/check.py','--build','access/results')
        job('access_example/check.py','--write')
    if mode in ('reuse','all'):
        job('reuse/run.py')
    verify_results(work,mode)
    if mode=='all':
        job('tools/export_tables.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',choices=['verify','original','reuse','videos','all'],default='videos')
    parser.add_argument('--workdir',type=Path,help='New external directory for inspecting inputs and results')
    parser.add_argument('--cache',type=Path,default=ROOT.parent/'recall-cache',help='External video source cache')
    parser.add_argument('--download',action='store_true',help='Retrieve missing public video inputs')
    parser.add_argument('--records',type=Path,default=RECORDS,help='Directory with the 88 separate numerical inputs')
    args=parser.parse_args()
    configure(args.records)
    if sys.version_info<(3,11) or not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        parser.error('Use Python 3.11+ with assertions enabled.')
    if args.run=='verify':
        verify()
        return
    if args.workdir and (args.workdir.exists() or args.workdir.resolve().is_relative_to(ROOT)):
        parser.error('Choose an unused directory outside the Git checkout.')
    with tempfile.TemporaryDirectory(prefix='region-recall-') as name:
        work = args.workdir.resolve() if args.workdir else Path(name)/'replay'
        cache = args.cache.resolve()
        if (cache.is_relative_to(ROOT) or ROOT.is_relative_to(cache) or
                cache.is_relative_to(work) or work.is_relative_to(cache)):
            parser.error('Choose separate directories for the source cache, checkout and results.')
        if not args.download and not cache.is_dir():
            parser.error('Run with --download once, or supply an existing --cache.')
        prepare(work,cache,args.download,args.run=="videos")
        run(work,args.run)
        if args.workdir:
            print('Results retained in',work)


if __name__ == '__main__':
    main()
