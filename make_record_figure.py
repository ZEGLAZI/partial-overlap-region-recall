"""Draw the exact integer boxes used in the two worked examples."""
from fractions import Fraction
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.pdfgen import canvas

root=Path(__file__).resolve().parent
r=json.loads((root/'experiment/examples/shared_rectangle.json').read_text('utf8'))
c=canvas.Canvas(str(root/'figures/overlap_record.pdf'),pagesize=(458,149),invariant=True)
c.setTitle('Two query lists evaluated on the same recorded overlaps')
ink='#172c3c'; muted='#374c5b'; grid='#a9b5b9';teal='#007c78';pale='#bde4dc';red='#923642'
def col(s): return colors.HexColor(s)
def label(x,y,t,size=9,bold=False,tint=ink):
    c.setFillColor(col(tint))
    c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    c.drawString(x,y,t)
def box(x,y,rect,cell,tint,fill=False,dash=(),lw=1.6):
    x0,y0,x1,y1=rect
    c.saveState();c.setStrokeColor(col(tint));c.setFillColor(col(tint))
    c.setLineWidth(lw);c.setDash(dash)
    c.rect(x+x0*cell,y+(r['height']-y1)*cell,(x1-x0)*cell,(y1-y0)*cell,fill=fill,stroke=not fill)
    c.restoreState()
def draw(x,y,g=None,query=None,anchors=False):
    cell=11.2
    if g is not None: box(x,y,g,cell,pale,True)
    if anchors:
        for a,color in zip(r['anchors'],['#9dcced','#f6d1a2']):box(x,y,a,cell,color,True)
    c.setStrokeColor(col(grid));c.setLineWidth(.36)
    for i in range(r['width'] + 1): c.line(x+i*cell,y,x+i*cell,y+r['height']*cell)
    for i in range(r['height'] + 1): c.line(x,y+i*cell,x+r['width']*cell,y+i*cell)
    if anchors:
        for a in r['anchors']: box(x,y,a,cell,ink,lw=.85)
    if g is not None: box(x,y,g,cell,teal,lw=2.2)
    if query is not None: box(x,y,query,cell,red,dash=(3,2),lw=1.4)
label(6,131,'Stored record',11,True)
label(123,131,'Query A',11,True)
label(299,131,'Query B',11,True)
draw(9,65,anchors=True)
label(7,48,f"Target area {r['target_area']}",8.5)
label(7,34,'Anchor overlaps ' + ', '.join(map(str, r['intersection_counts'])),8.5)


def area(rect):
    return (rect[2]-rect[0]) * (rect[3]-rect[1])


def intersection(a,b):
    return max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0, min(a[3],b[3])-max(a[1],b[1]))


targets = []
for left in range(r['width']):
    for right in range(left+r['min_side'],r['width']+1):
        for top in range(r['height']):
            for bottom in range(top+r['min_side'],r['height']+1):
                target = (left,top,right,bottom)
                if area(target) == r['target_area'] and [intersection(target,a) for a in r['anchors']] == r['intersection_counts']:
                    targets.append(target)
assert len(targets) == 2, 'The illustration has two target panels per query.'
threshold = Fraction(*r['iou_fraction'])
for start, queries in ((125,r['first_list']), (301,r['second_list'])):
    assert len(queries) == 1, 'Each query in this illustration contains one box.'
    query = queries[0]
    values = []
    for target in targets:
        overlap = intersection(query,target)
        values.append(Fraction(overlap,area(query)+area(target)-overlap))
    hits = [value >= threshold for value in values]
    outcome = 'Hit for both targets' if all(hits) else ('Decision depends on target' if any(hits) else 'Miss for both targets')
    for j,g in enumerate(targets):
        x=start+73*j
        label(x,115,'Target '+('L' if j==0 else 'R'),8,tint=muted)
        draw(x,61,g,query)
        label(x,46,'IoU  '+str(values[j]),8.3)
    label(start,29,outcome,9,True)
c.setStrokeColor(col(teal));c.setLineWidth(2);c.line(125,10,141,10)
label(146,7,'compatible target',8,tint=muted)
c.setStrokeColor(col(red));c.setLineWidth(1.5);c.setDash((3,2));c.line(250,10,266,10)
label(271,7,'query box',8,tint=muted)
c.save()
