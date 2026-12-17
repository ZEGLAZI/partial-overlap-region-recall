"""Draw the inference and evaluation steps used in the budget experiment."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

root=Path(__file__).resolve().parent
pdf=Canvas(str(root/'figures/method.pdf'),pagesize=(536,172))
pdf.setTitle('Budgeted stereo localization and retrospective evaluation')
def row(y,title,boxes,color):
    pdf.setFillColor(HexColor(color));pdf.setFont('Helvetica-Bold',11)
    pdf.drawString(2,y+60,title)
    for i,(heading,line1,line2) in enumerate(boxes):
        x=2+136*i
        pdf.setStrokeColor(HexColor(color));pdf.setLineWidth(.8)
        pdf.setFillColor(HexColor('#f6f7f8'));pdf.roundRect(x,y,122,50,5,fill=1)
        pdf.setFillColor(HexColor('#152c38'));pdf.setFont('Helvetica-Bold',9.4)
        pdf.drawString(x+6,y+34,heading)
        pdf.setFont('Helvetica',8.4)
        pdf.drawString(x+6,y+21,line1);pdf.drawString(x+6,y+9,line2)
        if i<3:
            pdf.setStrokeColor(HexColor('#526872'));pdf.line(x+123,y+25,x+133,y+25)
            pdf.line(x+130,y+28,x+133,y+25);pdf.line(x+130,y+22,x+133,y+25)
row(96,'Inference on one road observation',[
 ('Stereo geometry','Rank 60 road windows','from depth evidence.'),
 ('Window selection','Keep B windows using','the fixed German fit.'),
 ('Prompted masks','Five points per window,','three masks per point.'),
 ('Twenty output boxes','Score 38 features, apply','suppression and margins.')],'#275063')
row(8,'Partial annotation record and evaluation of a new prediction list',[
 ('Full-budget reference','Select a fixed prefix of','the full-budget list.'),
 ('Annotation record','Record target area and','its anchor intersections.'),
 ('Changed predictions','Test feasible hits and','misses for the new list.'),
 ('Region decision','Forced hit, forced miss','or both outcomes possible.')],'#78533c')
pdf.showPage();pdf.save()
