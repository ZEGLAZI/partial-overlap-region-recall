"""Draw the feasible threshold counts and the TUD lower bounds in Figure 7."""
import argparse
import csv
from pathlib import Path

import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from geometry import HERE, analyze, load


def build(destination):
    with (HERE/'results/intervals.csv').open(encoding='ascii', newline='') as stream:
        rows = {r['population']:r for r in csv.DictReader(stream)}
    example = next(r for r in load(HERE/'witnesses/mixed.json')
                   if r['key']=='MOT17-09/473' and r['j']==4)
    pairs = frozenset((a,b) for a,b,*_ in example['states'])
    masks, bounds, support = analyze(pairs)
    assert all(len(p)==4 for p in masks) and len(pairs)==31 and len(support)==20
    assert bounds[2:] == ((-10, 10), (-1, 1))

    fonts = Path(reportlab.__file__).resolve().parent/'fonts'
    for name, file in [('Vera','Vera.ttf'), ('Bold','VeraBd.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(fonts/file)))
    c = Canvas(str(destination), pagesize=(454,204), initialFontName='Vera', invariant=1)
    c.setAuthor('Oussama Zeglazi')
    c.setTitle('Threshold counts on MOT17 and the lower bound on average region recall on TUD')
    ink, gray, blue = '#17212C', '#53616F', '#145A94'

    def label(x,y,string,align='center',size=8.5,bold=False,color=ink):
        c.setFillColor(color)
        c.setFont('Bold' if bold else 'Vera',size)
        draw={'center':c.drawCentredString,'left':c.drawString,'right':c.drawRightString}[align]
        draw(x,y,string)

    def vertical(x,y,string):
        c.saveState()
        c.translate(x,y)
        c.rotate(90)
        label(0,0,string)
        c.restoreState()

    def line(x1,y1,x2,y2,color=gray,weight=0.7,dash=()):
        c.setStrokeColor(color)
        c.setLineWidth(weight)
        c.setDash(list(dash))
        c.line(x1,y1,x2,y2)

    def dot(x,y,filled,radius=2.8):
        c.setDash([])
        c.setStrokeColor(blue if filled else '#73818B')
        c.setFillColor(blue if filled else 'white')
        c.setLineWidth(0.9)
        c.circle(x,y,radius,fill=1,stroke=1)

    label(6,192,'(a) One pedestrian in MOT17', 'left',9.8,True)
    dot(17,176,False)
    label(24,173,'Marginal only','left',8.4)
    dot(102,176,True)
    label(109,173,'Attainable','left',8.4)
    origin_x,origin_y,step = 42,39,12.0
    line(34,31,168,31)
    line(34,31,34,164)
    for level in range(11):
        x,y = origin_x+step*level,origin_y+step*level
        line(x,31,x,28)
        line(34,y,31,y)
        if level%2==0:
            label(x,18,str(level))
            label(28,y-3,str(level),'right')
    for a in range(11):
        for b in range(11):
            dot(origin_x+step*a,origin_y+step*b,(a,b) in pairs)
    vertical(11,97,'Thresholds reached by SDP')
    label(100,3,'Thresholds reached by Faster R-CNN')

    label(204,192,'(b) Detector minus tracker on TUD', 'left',9.8,True)
    line(230,176,247,176,gray,1.4,(3,1.8))
    label(252,173,'Marginal counts','left',8.4)
    line(338,176,355,176,blue,1.9)
    label(360,173,'Common rectangle','left',8.4)
    left,right,bottom,top = 242,441,31,159
    def x(v):
        return left+(right-left)*v
    def y(points):
        return bottom+(top-bottom)*(points+10)/16
    for value in (-9,-6,-3,0,3,6):
        line(left,y(value),right,y(value),ink if value==0 else '#CDD6DD',
             0.95 if value==0 else 0.5)
        label(left-7,y(value)-3,str(value).replace('-','\u2212'),'right')
    for i in range(5):
        line(x(i/4),31,x(i/4),28)
        label(x(i/4),18,str(25*i))
    line(left,bottom,left,top)
    line(left,bottom,right,bottom)
    vertical(210,95,'Lower bound (recall points)')
    label((left+right)/2,3,'Weight given to TUD-Campus (%)')
    campus,city = rows['TUD-Campus'],rows['TUD-Stadtmitte']
    pooled = int(campus['targets']) / (int(campus['targets'])+int(city['targets']))
    for method in ('marginal','common'):
        values = [10*int(r[method+'_low'])/int(r['targets']) for r in (city,campus)]
        common = method=='common'
        line(x(0),y(values[0]),x(1),y(values[1]),
             blue if common else gray,1.9 if common else 1.4,() if common else (3,1.8))
        for weight in (pooled,0.5):
            value = (1-weight)*values[0]+weight*values[1]
            dot(x(weight),y(value),common,3.0)
            if common:
                label(x(weight)+5,y(value)+4,f'{value:+.2f}','left',8.3,True,blue)
    c.showPage()
    c.save()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    build(parser.parse_args().destination)
