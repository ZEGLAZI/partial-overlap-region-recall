"""Rebuild the budget plot from the archived counts. Requires ReportLab."""
import csv
from pathlib import Path
from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Drawing, String, Line, Circle, Rect, Polygon
from reportlab.lib.colors import HexColor

root=Path(__file__).resolve().parent
with (root/'data/ranking_summary.csv').open(encoding='utf-8-sig',newline='') as f:
    data={(r['cohort'],r['method'],int(r['K'])):100*int(r['hits50'])/int(r['n_gt']) for r in csv.DictReader(f)}

fig=Drawing(510,199)
ink=HexColor('#162D39')
grey=HexColor('#CAD1D4')
series=[('Stereo-geometric order','Geometric order','#647077','diamond',(2,2)),
        ('Native confidence of retained mask','Native mask confidence','#A34E23','square',(4,2)),
        ('Learned localization-quality ranking','Learned box score','#006A65','circle',None)]
def text(x,y,value,size=9,anchor='start',bold=False):
    fig.add(String(x,y,value,fontName='Helvetica-Bold' if bold else 'Helvetica',fontSize=size,fillColor=ink,textAnchor=anchor))
def line(x0,y0,x1,y1,color,weight=0.6,dash=None):
    fig.add(Line(x0,y0,x1,y1,strokeColor=color,strokeWidth=weight,strokeDashArray=dash))
def marker(x,y,color,shape):
    if shape=='circle':p=Circle(x,y,2.6)
    elif shape=='square':p=Rect(x-2.4,y-2.4,4.8,4.8)
    else:p=Polygon([x,y+3,x+3,y,x,y-3,x-3,y])
    p.fillColor=color;p.strokeColor=color;fig.add(p)
text(19,186,'Annotated regions recovered (%)',9)
for j,(group,title) in enumerate([('B1_GROUPED_OOF','Germany B1'),('B2_B3_DEVELOPMENT','Germany B2–B3'),('ITALY_TRANSFER','Italy')]):
    left=30+163*j;right=left+143;bottom=52;top=155
    x=lambda k:left+(k-5)/45*(right-left)
    y=lambda q:bottom+q/60*(top-bottom)
    text((left+right)/2,166,title,10,'middle',True)
    for k in (0,20,40,60):
        line(left,y(k),right,y(k),grey)
        if j==0:text(left-5,y(k)-2,str(k),7.8,'end')
    line(left,bottom,right,bottom,ink)
    for k in (5,10,20,50):
        line(x(k),bottom,x(k),bottom-2,ink)
        text(x(k),bottom-11,str(k),7.6,'middle')
    for method,_,rgb,shape,dash in series:
        coords=[(x(k),y(data[group,method,k])) for k in (5,10,20,50)]
        c=HexColor(rgb)
        for (u,v),(s,t) in zip(coords,coords[1:]):line(u,v,s,t,c,1.3,dash)
        for u,v in coords:marker(u,v,c,shape)
text(260,25,'Number of returned boxes per image',9,'middle')
for (xx,(_,label,rgb,shape,dash)) in zip([38,177,351],series):
    color=HexColor(rgb);line(xx,8,xx+19,8,color,1.3,dash);marker(xx+9.5,8,color,shape);text(xx+24,5.3,label,8.7)
renderPDF.drawToFile(fig,str(root/'figures/ranking_budget.pdf'))
