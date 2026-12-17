"""Rebuild the four small-region contrasts for the optional placement check from window_paired.csv."""
import csv
from pathlib import Path

import reportlab
from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, String
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

root = Path(__file__).resolve().parent
fonts = Path(reportlab.__file__).resolve().parent / 'fonts'
pdfmetrics.registerFont(TTFont('PlotBody', str(fonts / 'Vera.ttf')))
pdfmetrics.registerFont(TTFont('PlotBold', str(fonts / 'VeraBd.ttf')))
with (root / 'data/window_paired.csv').open(encoding='utf-8-sig', newline='') as stream:
    contrasts = {(row['group'], row['reference']): row for row in csv.DictReader(stream)
                 if row['method'] == 'conditional_guard' and row['cut'] == '0.5' and row['subset'] == 'small'}

figure = Drawing(526, 190)
ink = HexColor('#233E4A')
grid = HexColor('#CCD7DC')
colors = {'ITALY': HexColor('#006E63'), 'B23': HexColor('#345E94')}

def scale(value):
    return 156 + (float(value) + 18) * 211 / 54

def label(x, y, value, size=9, bold=False, anchor='start', color=ink):
    figure.add(String(x, y, value, fontName='PlotBold' if bold else 'PlotBody',
                      fontSize=size, textAnchor=anchor, fillColor=color))

def rule(x1, y1, x2, y2, color, width):
    figure.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width))

def number(value):
    return f'{float(value):+.2f}'.replace('-', '−')

for tick in (-15, 0, 15, 30):
    x = scale(tick)
    rule(x, 32, x, 169, ink if tick == 0 else grid, 0.9 if tick == 0 else 0.45)
    label(x, 18, str(tick).replace('-', '−'), size=8, anchor='middle')
label((scale(-18) + scale(36)) / 2, 3, 'Difference in recall (percentage points)', 8, anchor='middle')
label(525, 175, 'Difference [95% interval]', 9, True, 'end')

for group, title, first_y in [('ITALY', 'Italy · 67 small regions', 145), ('B23', 'Germany · 96 small regions', 78)]:
    color = colors[group]
    label(0, first_y + 20, title, 10.1, True, color=color)
    for reference, name, y in [('tail_replay_guard', 'Conditional vs replay', first_y),
                               ('independent_guard', 'Conditional vs fixed', first_y - 20)]:
        row = contrasts[group, reference]
        left, middle, right = [scale(row[field]) for field in ('lo', 'delta_pp', 'hi')]
        label(0, y - 3, name)
        rule(left, y, right, y, color, 1.5)
        for limit in (left, right):
            rule(limit, y - 3, limit, y + 3, color, 1)
        if group == 'ITALY':
            dot = Circle(middle, y, 3.8, strokeColor=color, fillColor=color)
        else:
            dot = Polygon([middle - 4, y, middle, y - 4, middle + 4, y, middle, y + 4],
                          strokeColor=color, fillColor=color)
        figure.add(dot)
        interval = f"{number(row['delta_pp'])}  [{number(row['lo'])}, {number(row['hi'])}]"
        label(525, y - 3, interval, 8.8, anchor='end')
renderPDF.drawToFile(figure, str(root / 'figures/conditional_placement.pdf'))
