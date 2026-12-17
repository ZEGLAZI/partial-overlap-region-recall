"""Portable replay of the additional comparisons. See README.md."""
from pathlib import Path
import tempfile,hashlib,subprocess,sys,shutil,json,csv,statistics,argparse,os
from service import assess
ROOT=Path(__file__).resolve().parent
def run(*a,stdin=None,stdout=None,cwd=None):
    subprocess.run(a,check=True,stdin=stdin,stdout=stdout,cwd=cwd,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
def py(name,*args,**kw):run(sys.executable,'-B',ROOT/(name+'.py'),*args,**kw)
def check(a,b):
    # Compare against a separately frozen digest before retaining any computed result.
    if b.parent == ROOT/'output':
        refs=json.loads((ROOT.parent/'output-sha256.json').read_text())
        key='reuse/output/'+b.name
        if refs[key]!=hashlib.sha256(a.read_bytes()).hexdigest():
            raise ValueError(f'Cannot reproduce {b.name}')
        shutil.copyfile(a,b)
    elif a.read_bytes()!=b.read_bytes():
        raise ValueError(f'Cannot reproduce {b.name}')
def read(f):return list(csv.DictReader(f.open()))
def digest(d):
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir() if f.name in ['in.dat','record.json','states','masks','queries.json','replies.dat','triples','log.json']}
def replay(d,bin,old):
    # The geometry executables receive stdin containing only the public lists and measurements.
    with (d/'in.dat').open('wb') as fp:py('public',d,stdout=fp)
    for name,dest in [('pairs','states'),('triple','triples'),('sweep','masks')]:
        with (d/'in.dat').open('rb') as src,(d/dest).open('wb') as out:
            run(bin/name,stdin=src,stdout=out,cwd=bin)
    if not old:py("prepare_log",d)

    if old:
        py('archive','answer',d)
        py('prepare_log',d,'archived')
        compare='archive.csv'
    else:
        py('results',d)
        py('metric',d)
        check(d/'metric.csv',ROOT/'output/metric.csv')
        py('history',d)
        compare='history.csv'
        with (d/'example.json').open('wb') as out:py('example',d,stdout=out)
        for f in ['results.csv','example.json']:check(d/f,ROOT/'output'/f)
    check(d/compare,ROOT/'output'/compare)
    py('sensitivity',d,'27000' if old else '17000')
    check(d/'ties.csv',ROOT/'output'/('old_ties.csv' if old else 'ties.csv'))
    totals=[x for x in read(d/compare) if x['earlier']=='1' and x['stage']=='checked']
    owner=(d/'replies.dat').read_text().splitlines()
    def reply(i):
        a,b,c=map(int,owner[i].split());return a,c
    for method in ['fresh','A','pair','joint']:
        py('plan',d/'triples',d/'log.json',method,d/'plan.json',cwd=bin)
        out=assess(json.loads((d/'plan.json').read_text()),reply)
        assert len(out)==len(totals)==6
        for row,tie in zip(totals,read(d/'ties.csv'),strict=True):
            n,lo,hi=out[row['sequence']]
            assert tie['sequence']==row['sequence'] and lo<=int(tie['actual'])<=hi
            assert n==int(row[method+'_checks'])
    print('PASS. Replayed all additional checks for',len(owner),'targets.')
    return digest(d)
def main():
    if not __debug__:raise ValueError('Run without -O')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw',type=Path,help='Optional directory containing the pinned source files')
    ap.add_argument('--download',action='store_true',help='Fetch missing files in --raw')
    ap.add_argument('--timing',type=Path,help='Re-time the new comparison, requires --raw')
    ap.add_argument('--videos',action='store_true',help='Use only public inputs and compare to the hash manifest')
    a=ap.parse_args()
    if (a.timing or a.download) and a.raw is None:ap.error('Specify --raw')
    if a.timing and a.timing.exists():ap.error('Choose an unused timing filename')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);bin=tmp/'tools';bin.mkdir()
        for k in ('pairs','triple','sweep'):
            run(os.environ.get('CXX','g++'),'-O3','-Wall','-std=c++17',ROOT/(k+'.cpp'),'-o',bin/k)
        py('small',bin)
        py('projections')
        d=tmp/'six'
        if a.raw is not None:
            py('stage',a.raw,d,*(['--download'] if a.download else []))
            py('predict',d/'detections.json',d/'queries.json')
            py('reply',d)
            for f in (ROOT/'inputs').iterdir():
                if f.is_file() and f.name in ('record.json','queries.json','replies.dat'):check(d/f.name,f)
            print('Source regeneration verified')
        else:
            shutil.copytree(ROOT/'inputs',d)
        fresh=replay(d,bin,False)
        if a.timing:py('timing',d,bin/'triple',a.timing)
        arc=tmp/'previous'
        py('archive','export',arc)
        previous=replay(arc,bin,True)
        if a.videos:
            payload = (json.dumps([fresh,previous],sort_keys=True,indent=2)+'\n').encode()
            assert hashlib.sha256(payload).hexdigest()==(ROOT/'expected.sha256').read_text().strip()
            print('PASS. Video packets, query plans, replies, masks, pair and triple sets.')
            return
        assert [fresh,previous]==json.loads((ROOT/'output/digests.json').read_text())
        timing=read(ROOT/'timing.csv')
        for method,total,median in [('scan',31261,233371040),('comparison',3117,1454894544)]:
            times=[int(t['ns']) for t in timing if t['method']==method and int(t['calls'])==total]
            assert len(times)==9 and statistics.median(times)==median
        print('PASS. Both packet digests, triple sets, tie replays, saved response plans and timing summaries.')
if __name__=='__main__':main()
