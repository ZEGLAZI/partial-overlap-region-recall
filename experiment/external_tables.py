"""Summarize the two frozen spatial rules for each additional panel and track discordant regions."""
import argparse
import csv
import io
from pathlib import Path
import zipfile


METHODS = ('joint', 'direct_greedy')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def paired_stages(rows, threshold):
    margins = dict(gains_query=0, gains_output=0, losses_query=0, losses_output=0)
    for methods in rows:
        a, b = (methods[m] for m in METHODS)
        hit_a, hit_b = (float(r['value']) >= threshold for r in (a, b))
        if hit_a == hit_b:
            continue
        losing = b if hit_a else a
        stage = 'query' if float(losing['ceiling']) < threshold else 'output'
        direction = 'gains' if hit_a else 'losses'
        margins[direction + '_' + stage] += 1
    return margins


def summarize(archive, output, tables):
    sequences = read_csv(output / 'external_direct_sequences.csv')
    if len(sequences) != 11 or any(r['status'] != 'complete' for r in sequences):
        raise ValueError('All eleven sequences are required for the manuscript table.')
    summaries, tex = [], []
    with zipfile.ZipFile(archive) as source:
        for panel, group in (('A', 'E4E68'), ('B', 'STRESS')):
            with source.open(group + '/regions.csv') as file:
                observations = {}
                for r in csv.DictReader(io.TextIOWrapper(file, encoding='utf8', newline='')):
                    if r['method'] in METHODS:
                        observations.setdefault((r['seq'], r['key'], r['gt']), {})[r['method']] = r
            if any(set(m) != set(METHODS) for m in observations.values()):
                raise ValueError('Missing paired observation in validated records.')
            complete = [r for r in sequences if r['panel'] == panel]
            subsets = [('all', complete)]
            if panel == 'A':
                largest = max(complete, key=lambda r: int(r['regions_total']))['sequence']
                subsets.append(('omit_largest', [r for r in complete if r['sequence'] != largest]))
            for name, seqs in subsets:
                selected = {r['sequence'] for r in seqs}
                obs = [m for (s, k, i), m in observations.items() if s in selected]
                row = dict(panel=panel, subset=name, sequences=len(seqs),
                           pairs=sum(int(r['pairs_total']) for r in seqs), regions=len(obs))
                assert row['regions'] == sum(int(r['regions_total']) for r in seqs)
                label = panel if name == 'all' else 'A, largest omitted'
                cells = [label, str(row['regions'])]
                for threshold, suffix in ((0.50, '50'), (0.70, '70')):
                    for field in ('intersection', 'direct', 'gains', 'losses'):
                        row[field + suffix] = sum(int(r[field + suffix]) for r in seqs)
                    hits = [sum(float(m[p]['value']) >= threshold for m in obs) for p in METHODS]
                    assert hits == [row['intersection' + suffix], row['direct' + suffix]]
                    signs = [int(r['net' + suffix]) for r in seqs]
                    wins, ties, losses = sum(x > 0 for x in signs), signs.count(0), sum(x < 0 for x in signs)
                    for key, value in zip(('seq_up', 'seq_tie', 'seq_down'), (wins, ties, losses)):
                        row[key + suffix] = value
                    stages = paired_stages(obs, threshold)
                    for field, value in stages.items():
                        row[field + suffix] = value
                    assert row['gains' + suffix] == stages['gains_query'] + stages['gains_output']
                    assert row['losses' + suffix] == stages['losses_query'] + stages['losses_output']
                    cells.extend([f'{hits[0]} / {hits[1]}', f'{wins} / {ties} / {losses}'])
                summaries.append(row)
                tex.append(' & '.join(cells) + r' \\')
    with (output / 'external_direct_panels.csv').open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    tables.mkdir(parents=True, exist_ok=True)
    (tables / 'decision_external_panels.tex').write_text('\n'.join(tex) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tables', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.archive, args.out, args.tables)
