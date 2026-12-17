"""Time fresh block-search processes on the four concatenated geometry packets."""
import argparse
import csv
import hashlib
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from geometry import HERE, PACKETS, load, records
from resolve import build, input_row


def cpu():
    if platform.system() == 'Windows':
        import winreg
        location = r'HARDWARE\DESCRIPTION\System\CentralProcessor\0'
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,location) as key:
            return winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    return platform.processor() or platform.machine()


def expected_digest():
    digest = hashlib.sha256()
    for name in PACKETS:
        for item in load(HERE/'witnesses'/(name+'.json')):
            row = ' '.join(str(x) for state in item['states'] for x in state)
            digest.update((row + '\n').encode('ascii'))
    return digest.hexdigest()


def measure(destination):
    fingerprint = expected_digest()
    seconds = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        command = build(work)
        source, result = work/'records.txt', work/'answers.txt'
        with source.open('w', encoding='ascii') as stream:
            for name in PACKETS:
                for frame, _, target in records(name):
                    stream.write(input_row(frame, target, 100)+'\n')
        for run in range(6):
            start = time.perf_counter()
            subprocess.run([*command,str(source),str(result)],check=True)
            elapsed = time.perf_counter() - start
            actual = hashlib.sha256(result.read_text('ascii').encode('ascii')).hexdigest()
            assert actual == fingerprint
            if run:
                seconds.append(elapsed)
    with destination.open('x',encoding='utf8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['run','wall_seconds','cpu','operating_system','sha256_lf_output'])
        for run, elapsed in enumerate(seconds,1):
            writer.writerow([run, f'{elapsed:.6f}',cpu(),platform.system(),fingerprint])
    print(cpu(), 'Median and range (s):',statistics.median(seconds),min(seconds),max(seconds))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    measure(parser.parse_args().destination)
