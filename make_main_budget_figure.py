"""Plot the recorded localization/query-budget trade-off for the main paper.

The three curves use acquisition_counts.csv at 15, 30, 45 and 60 windows.
The direct-box comparator is recorded only at 30 windows; it is plotted as
one hollow diamond, without interpolation or invented evaluations.
Its count is checked against both response_counts.csv (the source of the
site-comparison table) and followup_counts.csv (the source of the matched
acquisition-control table).
"""
from pathlib import Path
import csv

from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Drawing, Line, Circle, Rect, Polygon, String
from reportlab.lib.colors import HexColor


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'experiment/results'
BUDGETS = (15, 30, 45, 60)
PANELS = (
    ('B1', 'Germany B1', 'Grouped out-of-fold', 247),
    ('B23', 'Germany B2-B3', 'Development', 285),
    ('ITALY', 'Italy', 'Transfer', 209),
)
DESIGN = (
    ('intersection', 'Intersection coverage', '#007F7B', 'circle', None),
    ('geometric', 'Stereo order', '#5E6872', 'triangle', (2, 2)),
    ('singleton', 'Individual support scores', '#386CB0', 'square', (5, 2)),
)
DIRECT_COLOUR = '#C46A1B'


def read(name):
    with (RESULTS / name).open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def load_values():
    counts = {}
    for row in read('acquisition_counts.csv'):
        key = row['group'], row['method'], int(row['windows'])
        if key in counts:
            raise ValueError(f'Duplicate budget record: {key}')
        counts[key] = row
    direct = {}
    response = read('response_counts.csv')
    followup = read('followup_counts.csv')
    image_records = read('followup_images.csv')
    for group, _, _, n in PANELS:
        for method, *_ in DESIGN:
            for budget in BUDGETS:
                row = counts[group, method, budget]
                assert int(row['n']) == n and int(row['k']) == 20
                assert int(row['prompts']) == 5 * budget
                assert int(row['masks']) == 15 * budget
        at_60 = {int(counts[group, m, 60]['hit50']) for m, *_ in DESIGN}
        assert len(at_60) == 1, 'All windows must give the same output list.'
        a, = [r for r in response if r['group'] == group
              and r['method'] == 'direct' and float(r['threshold']) == .5]
        b, = [r for r in followup if r['group'] == group
              and r['method'] == 'direct_greedy']
        assert int(a['regions']) == int(b['n']) == n
        assert int(a['hits']) == int(b['a50'])
        windows = {int(r['windows']) for r in image_records
                   if r['group'] == group and r['method'] == 'direct_greedy'}
        assert windows == {30}, 'Revise the figure if new direct budgets are recorded.'
        direct[group] = int(a['hits'])
    return counts, direct


def make():
    counts, direct = load_values()
    fig = Drawing(550, 280)
    ink = HexColor('#233940')
    grid = HexColor('#DCE3E5')

    def text(x, y, value, size=9, anchor='start', bold=False, colour=ink):
        fig.add(String(x, y, value, fontName='Helvetica-Bold' if bold else 'Helvetica',
                       fontSize=size, fillColor=colour, textAnchor=anchor))

    def line(x1, y1, x2, y2, colour, weight=.6, dash=None):
        fig.add(Line(x1, y1, x2, y2, strokeColor=colour, strokeWidth=weight,
                     strokeDashArray=dash))

    def marker(x, y, colour, shape, hollow=False):
        radius = 4.9 if hollow else 2.9
        if shape == 'circle':
            point = Circle(x, y, radius)
        elif shape == 'square':
            point = Rect(x-radius, y-radius, 2*radius, 2*radius)
        elif shape == 'diamond':
            point = Polygon([x, y-radius, x+radius, y, x, y+radius, x-radius, y])
        else:
            point = Polygon([x, y+radius+.5, x+radius+.5, y-radius,
                             x-radius-.5, y-radius])
        point.strokeColor = colour
        point.strokeWidth = 1.35 if hollow else .75
        point.fillColor = None if hollow else colour
        fig.add(point)

    text(39, 265, 'Region recall (%) at box IoU 0.50', 10)
    text(535, 265, '20 returned boxes', 9, 'end')
    for panel_index, (group, title, role, n) in enumerate(PANELS):
        left, width, bottom, height = 39 + 174 * panel_index, 148, 100, 122
        xx = lambda budget: left + width * (budget-15) / 45
        yy = lambda value: bottom + height * (value-20) / 45
        text(left + width/2, 245, title, 10.5, 'middle', True)
        text(left + width/2, 232, role, 8.5, 'middle')
        for tick in (20, 30, 40, 50, 60):
            line(left, yy(tick), left+width, yy(tick), grid)
            if panel_index == 0:
                text(left-7, yy(tick)-3, str(tick), 8.8, 'end')
        line(left, bottom, left, bottom+height, grid, .75)
        line(left, bottom, left+width, bottom, grid, .75)
        for budget in BUDGETS:
            line(xx(budget), bottom, xx(budget), bottom-3, grid, .75)
            text(xx(budget), 84, str(budget), 9, 'middle')
        # Draw the primary curve last, then leave the direct diamond unfilled
        # so exact coincidences with the primary curve remain visible.
        for method, _, rgb, shape, dash in (DESIGN[1], DESIGN[2], DESIGN[0]):
            points = [(xx(b), yy(100 * int(counts[group, method, b]['hit50']) / n))
                      for b in BUDGETS]
            colour = HexColor(rgb)
            for (x, y), (u, v) in zip(points, points[1:]):
                line(x, y, u, v, colour, 1.4, dash)
            for x, y in points:
                marker(x, y, colour, shape)
        marker(xx(30), yy(100 * direct[group] / n), HexColor(DIRECT_COLOUR),
               'diamond', hollow=True)

    text(287, 65, 'Windows submitted to the segmenter per stereo pair', 9.5, 'middle')
    legend = [
        (32, 38, DESIGN[0]),
        (286, 38, DESIGN[1]),
        (32, 17, DESIGN[2]),
    ]
    for x, y, (_, label, rgb, shape, dash) in legend:
        colour = HexColor(rgb)
        line(x, y, x+22, y, colour, 1.4, dash)
        marker(x+11, y, colour, shape)
        text(x+30, y-3, label, 9.2)
    marker(297, 17, HexColor(DIRECT_COLOUR), 'diamond', hollow=True)
    text(316, 14, 'Direct-box coverage (30 windows only)', 9.2)

    destination = ROOT / 'figures/localization_budget.pdf'
    renderPDF.drawToFile(fig, str(destination))
    for group, _, _, n in PANELS:
        details = ', '.join(f'{m}: {[int(counts[group, m, b]["hit50"]) for b in BUDGETS]}'
                            for m, *_ in DESIGN)
        print(f'{group}, n={n}: {details}; direct at 30: {direct[group]}')
    print(destination)


if __name__ == '__main__':
    make()
