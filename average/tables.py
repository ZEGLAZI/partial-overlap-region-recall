"""Numerical bodies of the two tables on the ten-threshold comparison."""
from decimal import Decimal


def points(value, targets):
    return format(Decimal(10*value) / Decimal(targets), '.2f')


def table_rows(intervals, checks):
    schedules = {(x['population'], x['order'], x['method']): x for x in checks}
    bounds_table = []
    checks_table = []
    for r in intervals:
        name, size = r['population'], r['targets']
        label = {'Three delay videos': 'Three MOT15 videos'}.get(name, name)
        if label in ('TUD-Campus', 'ETH-Sunnyday'):
            bounds_table.append(r'\midrule')
            checks_table.append(r'\midrule')
        cells = [label, str(size)]
        for method in ('threshold', 'monotone', 'marginal', 'common'):
            low, high = (points(r[method+'_'+end],size) for end in ('low', 'high'))
            cells.append(r'\(['+low+','+high+r']\)')
        cells.append(r'\('+points(r['observed'], size)+r'\)')
        bounds_table.append(' & '.join(cells) + r' \\')
        cells = [label, str(r['all_pairs']), str(r['endpoint_pairs'])]
        for order in ('file','width'):
            for method in ('marginal','common'):
                data = schedules[name, order, method]
                cells.append(str(data['checks'])+'/'+str(data['openings']))
        checks_table.append(' & '.join(cells) + r' \\')
    return {'table_S55.tex':'\n'.join(bounds_table)+'\n',
            'table_S56.tex':'\n'.join(checks_table)+'\n'}
