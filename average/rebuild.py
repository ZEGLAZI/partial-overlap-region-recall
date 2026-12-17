"""Recompute the ten-threshold witness sets directly from the four overlap packets."""
import json
import os
import sys
from pathlib import Path
import subprocess
import tempfile

from geometry import HERE, PACKETS, records
from time_blocks import expected_digest


def compute():
    destination = HERE/'witnesses'
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as name:
        compiler = os.environ.get('CXX', 'g++')
        exe = Path(name)/'counts'
        subprocess.run([compiler, '-std=c++17', '-O3', '-DSINGLE_PACKET',
                        HERE.parent/'reuse/pairs.cpp', '-o', exe], check=True)
        for tag in PACKETS:
            if tag=='mixed' and '--videos' in sys.argv:
                continue
            keys, inputs = [], []
            for frame, index, target in records(tag):
                anchors, a, b = [frame[k] for k in ('anchors', 'first', 'second')]
                fields = [frame['width'], frame['height'], target['area'], frame['min_side'],
                          len(anchors),len(a),len(b),0]
                for box, value in zip(anchors, target['values'], strict=True):
                    fields.extend([*box, value])
                for box in a+b:
                    fields.extend(box)
                inputs.append(' '.join(map(str, fields)))
                keys.append((frame['group'], frame['key'], index))
            result = subprocess.run([exe], input='\n'.join(inputs)+'\n', text=True,
                                    stdout=subprocess.PIPE, check=True)
            out = []
            for (group,key,j), line in zip(keys, result.stdout.splitlines(), strict=True):
                values = list(map(int, line.split()))
                assert values and len(values) % 6 == 0
                states = [values[i:i+6] for i in range(0,len(values),6)]
                out.append(dict(group=group,key=key,j=j,states=states))
            (destination/(tag+'.json')).write_text(json.dumps(out, separators=(',',':'))+'\n')
            print(tag, len(keys), 'occurrences')
    if '--videos' not in sys.argv:
        print('Witness SHA-256', expected_digest())


if __name__ == '__main__':
    compute()
