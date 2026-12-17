"""Draw the upper-endpoint trace from the hundredth packet evaluation and direct responses."""
import json
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'experiment'


def signed(code):
    return code // 2 - code % 2


def trace(rows, by_width):
    high = sum(r[1] for r in rows)
    remaining = [r for r in rows if r[0] != r[1]]
    if by_width:
        remaining.sort(key=lambda r:r[0]-r[1])
    values = [high]
    for _, upper, actual in remaining:
        high += actual - upper
        values.append(high)
    return values, next(i for i, v in enumerate(values) if v < 0)


def make():
    actual = {(r['key'],r['j']): r['codes'] for r in json.loads(
        (EXP/'precision_inputs/direct_decisions.json').read_text('utf8')) if r['group']=='MOT17'}
    records = json.loads((EXP/'results/witnesses_100.json').read_text('utf8'))
    fonts = Path(reportlab.__file__).resolve().parent / 'fonts'
    pdfmetrics.registerFont(TTFont('Vera',str(fonts/'Vera.ttf')))
    pdfmetrics.registerFont(TTFont('VeraBd',str(fonts/'VeraBd.ttf')))
    c = Canvas(str(ROOT/'figures/recheck_path.pdf'),pagesize=(610,214),invariant=True,initialFontName='Vera')
    c.setTitle('MOT17, first panel (707 occurrences)')
    ink, blue, red = ('#24313b','#194f71','#aa4b24')
    for k,t in enumerate(('1/2','7/10')):
        rows = []
        for r in records:
            if r['group']=='MOT17' and r['threshold']==t:
                delta=list(map(signed,map(int,r['witnesses'])))
                rows.append((min(delta),max(delta),signed(actual[r['key'],r['j']][k])))
        origin = 40 + 302*k
        xx = lambda x: origin + 248*x/350
        yy = lambda y: 44 + (y+60)*128/320
        c.setFillColor(HexColor(ink));c.setFont('VeraBd',10)
        c.drawString(origin,187,'(a)  MOT17, first panel (707) at IoU 0.50' if k==0 else '(b)  MOT17, first panel (707) at IoU 0.70')
        c.setFont('Vera',8)
        for val in (-50,0,50,100,150,200,250):
            yp=yy(val)
            c.setDash();c.setStrokeColor(HexColor('#7c878d' if val==0 else '#e0e5e6'))
            c.setLineWidth(.9 if val==0 else .45);c.line(origin,yp,xx(350),yp)
            c.setFillColor(HexColor(ink));c.drawRightString(origin-5,yp-3,str(val))
        for val in (0,100,200,300,350):
            c.drawCentredString(xx(val),31,str(val))
        c.drawCentredString(xx(175),17,'Pedestrian occurrences checked')
        for by_width,color in ((False,red),(True,blue)):
            vals,stop=trace(rows,by_width)
            c.setStrokeColor(HexColor(color));c.setLineWidth(1.7)
            c.setDash([] if by_width else [4,2])
            path=c.beginPath();path.moveTo(xx(0),yy(vals[0]))
            for i,v in enumerate(vals[1:],1):
                path.lineTo(xx(i),yy(v))
            c.drawPath(path);c.setDash();c.setFillColor(HexColor(color))
            c.circle(xx(stop),yy(vals[stop]),2.4,stroke=0,fill=1)
            c.setFont('VeraBd',9)
            if by_width:
                c.drawRightString(xx(stop)-4,yy(vals[stop])-12,str(stop))
            else:
                c.drawString(xx(stop)+3,yy(vals[stop])+6,str(stop))
        c.setFont('Vera',8); c.setFillColor(HexColor(ink))
        for off,color,dash,label in ((0,blue,[],'Widest first'),(84,red,[4,2],'File order')):
            x=origin+off;c.setStrokeColor(HexColor(color));c.setDash(dash);c.line(x,176,x+13,176)
            c.drawString(x+17,173,label)
    c.setDash();c.saveState();c.translate(9,110);c.rotate(90);c.setFont('Vera',8)
    c.drawCentredString(0,0,'Upper hit-count difference');c.restoreState()
    c.showPage();c.save()


if __name__=='__main__':
    make()
