"""Draw Figure 1 from the common-target and annotation-check results."""
from argparse import ArgumentParser
from pathlib import Path

import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from table_rows import indexed, load


def build(output):
    results = indexed(load('results/coupling.csv'), ('scope', 'threshold', 'scale'))
    checks = indexed(load('results/policies.csv'), ('scope', 'threshold', 'policy'))
    fonts = Path(reportlab.__file__).resolve().parent / 'fonts'
    for name, file in [('Vera', 'Vera.ttf'), ('Bold', 'VeraBd.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    c = Canvas(str(output), pagesize=(446, 232), initialFontName='Vera', invariant=1)
    c.setAuthor('Oussama Zeglazi')
    c.setTitle('Separate and common-target bounds on the difference in hit counts')
    ink, gray, blue, teal = '#17212C', '#53616F', '#145A94', '#13604D'

    def label(x, y, string, size=9.0, bold=False, color=ink, align='left'):
        c.setFillColor(color)
        c.setFont('Bold' if bold else 'Vera', size)
        draw = {'left': c.drawString, 'center': c.drawCentredString, 'right': c.drawRightString}[align]
        draw(x, y, string)

    def line(x1, y1, x2, y2, color, width, dash=()):
        c.setStrokeColor(color)
        c.setLineWidth(width)
        c.setDash(list(dash))
        c.line(x1, y1, x2, y2)

    def number(x):
        return str(x).replace('-', '\N{MINUS SIGN}')

    def panel(top, title, rows, ticks, left, right):
        label(3, top, title, 10.1, True)
        label(438, top, 'Bounds (hits)', 9, True, align='right')
        y0, step = top - 19, 17.5
        base = y0 - step * (len(rows)-1) - 9

        def place(value):
            return 128 + (value-left)*225/(right-left)

        for value in ticks:
            x = place(value)
            line(x, y0 + 8, x, base, ink if value == 0 else '#CCD3D8',
                 0.9 if value == 0 else 0.55, (2.5, 1.7) if value == 0 else ())
            label(x, base-11, number(value), 8.1, align='center')
        for j, (name, r, prefix) in enumerate(rows):
            y = y0-step*j
            low, high = (int(r[prefix + end]) for end in ('low', 'high'))
            color = {'marginal_': gray, 'joint_': blue, 'final_': teal}[prefix]
            label(8, y-3.1, name)
            line(place(low), y, place(high), y, color, 2.45)
            for value in (low, high):
                line(place(value), y-3.7, place(value), y+3.7, color, 1.7)
            label(438, y-3.2, '['+number(low)+', '+number(high)+']',
                  9.2, high < 0, color, 'right')

    rows = []
    for name in ('CARD-A', 'CARD-B'):
        r = results[name, '1/2', '100']
        rows.extend([(name+', separate', r, 'marginal_'),
                     (name+', common', r, 'joint_')])
    panel(217, '(a) Intersection coverage minus direct coverage',
          rows, range(-7, 3), -7, 2)
    line(3, 113, 438, 113, '#AAB4BB', 0.6)
    r = results['Pooled-MOT17', '1/2', '100']
    rows = [('Separate', r, 'marginal_'), ('Common', r, 'joint_')]
    for policy, name in [('width', 'Width'), ('frame', 'Frame')]:
        row = checks['Pooled-MOT17', '1/2', policy]
        rows.append((name+', '+row['checks']+' checks', row, 'final_'))
    panel(98, '(b) MOT17, second panel (694)  |  Faster R-CNN minus SDP', rows, range(-300, 201, 100), -300, 215)
    c.showPage()
    c.save()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    build(parser.parse_args().pdf)
