"""Recompute all attainable threshold counts from an overlap-only packet."""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from geometry import HERE, PACKETS, ROOT, forward, identity, load


def build(work):
    files = [HERE/'GridBounds.cs', HERE/'ThresholdSweep.cs']
    if os.name == 'nt':
        compiler = (Path(os.environ['WINDIR']) / 'Microsoft.NET' /
                    'Framework64/v4.0.30319/csc.exe')
        if compiler.is_file():
            exe = work / 'GridBounds.exe'
            subprocess.run([str(compiler), '/nologo', '/checked+', '/optimize+',
                            '/out:'+str(exe), *map(str, files)], check=True)
            return [str(exe)]
    mcs, mono = shutil.which('mcs'), shutil.which('mono')
    if mcs and mono:
        exe = work / 'GridBounds.exe'
        subprocess.run([mcs, '-checked+', '-optimize+', '-out:'+str(exe),
                        *map(str, files)], check=True)
        return [mono, str(exe)]
    dotnet = shutil.which('dotnet')
    if not dotnet:
        raise RuntimeError('A .NET 8 SDK or a C# compiler with its runtime is needed.')
    source, output = work/'source', work/'compiled'
    source.mkdir()
    for path in [*files, HERE/'GridBounds.csproj']:
        shutil.copyfile(path, source/path.name)
    subprocess.run([dotnet, 'build', str(source/'GridBounds.csproj'), '-c', 'Release',
                    '-o', str(output)], check=True)
    return [dotnet, str(output/'GridBounds.dll')]


def input_row(frame, target, scale):
    width, height, side = frame['width'], frame['height'], frame['min_side']
    fields = [width, height, side, target['area'], scale]
    if width*height > 2**30 or height >= 2**24 or side < 1:
        raise ValueError('Unsupported image dimensions or minimum side')
    if min(width, height, target['area']) < 1 or scale not in (0, 10, 100):
        raise ValueError('Invalid geometry or precision')
    fields.extend(len(frame[key]) for key in ('anchors', 'first', 'second'))
    for box, value in zip(frame['anchors'], target['values'], strict=True):
        if value < 0 or (scale and value > scale):
            raise ValueError('Invalid stored overlap')
        fields.extend([*box, value])
    for key in ('first', 'second'):
        for box in frame[key]:
            fields.extend(box)
    if not all(type(v) is int and 0 <= v < 2**31 for v in fields):
        raise ValueError('Expected nonnegative 32-bit integers')
    return ' '.join(map(str, fields))


def both_searches(command, work, cases):
    input_file = work/'inputs.txt'
    output = work/'blocks.txt'
    sweep = work/'sweep.txt'
    with input_file.open('w', encoding='ascii') as stream:
        for frame, target, scale in cases:
            stream.write(input_row(frame, target, scale)+'\n')
    subprocess.run([*command, str(input_file), str(output)], check=True)
    subprocess.run([*command, str(input_file), str(sweep), '--sweep'], check=True)
    with output.open(encoding='ascii') as blocks, sweep.open(encoding='ascii') as swept:
        for case, row, check in zip(cases, blocks, swept, strict=True):
            encoded = [] if row.strip() == 'empty' else list(map(int,row.split()))
            assert len(encoded) % 6 == 0
            states = [encoded[i:i+6] for i in range(0, len(encoded), 6)]
            reference = [] if check.strip() == 'empty' else list(map(int,check.split()))
            assert [11*a+b for a,b,*_ in states] == reference
            for a, b, *box in states:
                assert (a, b) == forward(*case, box)
            yield states


def calculate(command, work, packet):
    targets = [(f, j, t) for f in packet['frames'] for j, t in enumerate(f['targets'])]
    cases = [(f, t, packet['scale']) for f, _, t in targets]
    result = []
    for (f, j, _), states in zip(targets, both_searches(command, work, cases), strict=True):
        group, key, index = identity(f, j)
        result.append(dict(group=group, key=key, j=index, states=states))
    return result


def report_order(rows):
    """Report the equal-threshold mean separately for each pair of prediction lists."""
    for group in dict.fromkeys(row['group'] for row in rows):
        population = [row for row in rows if row['group'] == group]
        if any(not row['states'] for row in population):
            print(group, 'Inconsistent record. No ranking is reported for this group.')
            continue
        low = high = 0
        for row in population:
            differences = [a-b for a, b, *_ in row['states']]
            low += min(differences)
            high += max(differences)
        verdict = 'undetermined'
        if low > 0:
            verdict = 'first list has higher mean region recall'
        elif high < 0:
            verdict = 'second list has higher mean region recall'
        elif low == high == 0:
            verdict = 'equal mean region recall'
        print(f'{group}: [{low}, {high}] / {10*len(population)}. {verdict}.')


def verify_geometry():
    from examples import examples, exhaustive
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        command = build(work)
        small = examples()
        empty = 0
        for case, states in zip(small, both_searches(command, work, small), strict=True):
            pairs = frozenset((a, b) for a, b, *_ in states)
            assert pairs == exhaustive(*case)
            empty += int(not pairs)
        assert empty == 14 and len(small) == 146
        print('Two searches agree with enumeration on 144 controls and two constructions.', flush=True)
        for name, (packet, _) in PACKETS.items():
            fresh = calculate(command, work, load(ROOT/packet))
            stored = load(HERE/'witnesses'/(name+'.json'))
            for current, reference in zip(fresh, stored, strict=True):
                assert current == reference, (name, current['key'], current['j'])
            print(name, len(fresh), 'complete sets and witnesses reproduced.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        rows = calculate(build(work), work, load(args.packet))
    with args.destination.open('x', encoding='utf8') as stream:
        json.dump(rows, stream, separators=(',',':'))
        stream.write('\n')
    print(len(rows), 'target records.')
    report_order(rows)
