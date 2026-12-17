"""Draw the public alternative rectangles for Figure 3. Requires ReportLab."""
import argparse
from pathlib import Path
import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from comparisons import ROOT,load
from export_mot import best

def figure(output):
    directory=ROOT/'curator'/'inputs'
    panel=load(directory/'packet.json')
    records=load(directory/'witnesses.json')
    f=next(r for r in panel['frames'] if r['key']=='MOT17-10/33')
    states=next(r['witnesses'] for r in records
                if r['key']==f['key'] and r['j']==18 and r['threshold']=='1/2')
    assert f['targets'][18]['area']==1323
    fontdir=Path(reportlab.__file__).resolve().parent/'fonts'
    pdfmetrics.registerFont(TTFont('Vera',str(fontdir/'Vera.ttf')))
    pdfmetrics.registerFont(TTFont('VeraBold',str(fontdir/'VeraBd.ttf')))
    c=Canvas(str(output),pagesize=(426,207),initialFontName='Vera',invariant=1)
    c.setTitle('Two attainable decisions for a pedestrian in frame 33 of MOT17-10')
    c.setAuthor('Oussama Zeglazi')
    ink='#17212C';blue='#145A94';red='#A74321'
    def label(x,y,s,color=ink,size=9,bold=False):
        c.setFillColor(color)
        c.setFont('VeraBold' if bold else 'Vera',size)
        c.drawString(x,y,s)
    def stroke(color,dash,width):
        c.setStrokeColor(color);c.setDash(dash);c.setLineWidth(width)
    stroke('#BBC3C7',[],0.65)
    c.line(213,8,213,198)
    for k,start,head in (('2',3,'(a) Only Faster R-CNN hits'),('1',222,'(b) Only SDP hits')):
        target=states[k]
        a,b=[best(target,f[field]) for field in ('first','second')]
        label(start+1,190,head,size=10,bold=True)
        def x(t):
            return start+14+1.84*(t-501)
        def y(t):
            return 176-1.84*(t-442)
        def rect(box,color,dash,line_width):
            stroke(color,dash,line_width)
            c.rect(x(box[0]),y(box[3]),x(box[2])-x(box[0]),y(box[1])-y(box[3]))
        for val in (450,470,490,510,530):
            stroke('#D4D9DD',[],0.5)
            c.line(x(502),y(val),x(538),y(val))
            label(start,y(val)-2.5,str(val),'#414C55',7)
        for val in (505,520,535):
            stroke('#D4D9DD',[],0.5)
            c.line(x(val),y(445),x(val),y(530))
            label(x(val)-6.4,2,str(val),'#414C55',7)
        rect(target,ink,[],1.45)
        rect(a['box'],blue,[5,2],1.3)
        rect(b['box'],red,[3,1.3,1,1.3],1.35)
        for pos,color,dash,name,detail in [(145,ink,[],'Target',f'Left edge {target[0]}'),
            (100,blue,[5,2],'Faster R-CNN',f"IoU  {a['i']/a['u']:.3f}"),
            (55,red,[3,1.3,1,1.3],'SDP',f"IoU  {b['i']/b['u']:.3f}")]:
            stroke(color,dash,1.45);c.line(start+91,pos+3,start+107,pos+3)
            label(start+113,pos,name,color,8.5,True)
            label(start+113,pos-14,detail)
    c.showPage()
    c.save()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf',type=Path)
    figure(parser.parse_args().pdf)
