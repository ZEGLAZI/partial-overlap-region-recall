"""Draw the decision intervals on their respective hit-count scales."""
import csv
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

ROOT=Path(__file__).resolve().parents[1]


def read(path, **filters):
    with path.open(encoding="utf-8-sig",newline="") as f:
        matches=[r for r in csv.DictReader(f) if all(r[k]==v for k,v in filters.items())]
    assert len(matches)==1
    return matches[0]


def make(path):
    fan=read(ROOT/"experiment/results/precision_summary.csv",group="Fan",threshold="1/2",scale="100")
    mot=read(ROOT/"curator/results/sequences.csv",scope="Pooled-MOT17",threshold="1/2")
    c=Canvas(str(path),pagesize=(608,190),invariant=True)
    c.setAuthor("Oussama Zeglazi")
    c.setTitle("Recall ordering before and after annotation checks")
    ink,muted,teal,light=map(HexColor,("#192c35","#516570","#006e6a","#d6dfe1"))
    def panel(x,title,subtitle,domain,ticks,segments,actual):
        x0,x1=x+9,x+280
        scale=lambda v:x0+(v-domain[0])*(x1-x0)/(domain[1]-domain[0])
        c.setFillColor(ink);c.setFont("Helvetica-Bold",11);c.drawString(x,173,title)
        c.setFont("Helvetica",9);c.drawString(x,158,subtitle)
        c.setLineWidth(.55);c.setStrokeColor(light)
        for v in ticks:
            c.line(scale(v),36,scale(v),124)
        c.setStrokeColor(muted);c.setDash(2.4,2.1);c.line(scale(0),36,scale(0),124);c.setDash()
        for y,descr,a,b,col in segments:
            c.setFillColor(ink);c.setFont("Helvetica",9)
            c.drawString(x,y+11,descr)
            c.setFont("Helvetica-Bold",9.5);c.drawRightString(x1,y+11,f"[{a}, {b}]")
            c.setStrokeColor(col);c.setLineWidth(4);c.line(scale(a),y,scale(b),y)
            c.setLineWidth(1.2)
            for v in (a,b):c.line(scale(v),y-4.3,scale(v),y+4.3)
        c.setStrokeColor(muted);c.setLineWidth(.7);c.line(x0,37,x1,37)
        c.setFont("Helvetica",8);c.setFillColor(muted)
        for v in ticks:
            c.line(scale(v),37,scale(v),34);c.drawCentredString(scale(v),23,str(v))
        c.setFont("Helvetica",8.7);c.setFillColor(ink)
        c.drawString(x,6,"Fully annotated gap = "+str(actual)+" hits (first list minus second).")
    blue=HexColor("#427088")
    panel(8,"(a) Road defects, 64 components","Disparity proposals minus Selective Search",
          (-4,22),[0,5,10,15,20],
          [(106,"Record alone",int(fan["low"]),int(fan["high"]),teal)],int(fan["direct"]))
    panel(315,"(b) Pedestrians, 694 occurrences","Faster R-CNN minus SDP",
          (-305,210),[-300,-200,-100,0,100,200],
          [(106,"Record alone",int(mot["low"]),int(mot["high"]),blue),
           (62,"After "+mot["width"]+" selected checks",int(mot["stop_low"]),int(mot["stop_high"]),teal)],
          int(mot["gap"]))
    c.showPage();c.save()


if __name__=="__main__":
    make(ROOT/"figures/review_cases.pdf")
