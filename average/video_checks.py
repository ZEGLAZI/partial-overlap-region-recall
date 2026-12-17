"""Recompute the original checking orders for the three video packets."""
from check import HERE, csv_text, read_answers, reconstruct, summarize


def run():
    intervals,checks = [],[]
    for name in ('later','tud','delay'):
        groups = reconstruct(name)
        answers = read_answers(name)
        assert set(answers)=={item.key for group in groups.values() for item in group}
        for label,items in groups.items():
            summary,orders = summarize(label,items,answers)
            intervals.append(summary)
            checks.extend(orders)
    destination = HERE/'results'
    destination.mkdir(exist_ok=True)
    for name,rows in [('checks',checks),('intervals',intervals)]:
        (destination/(name+'.csv')).write_text(csv_text(rows),encoding='utf8',newline='\n')


if __name__ == '__main__':
    run()
