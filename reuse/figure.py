"""Figure 8. Exact count triples, including the triplet ruled out by the joint search."""
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8.3})
def draw(path):
    d=json.loads((Path(__file__).parent/'output/example.json').read_text())
    rows=[z[:3] for z in d['states']]
    assert rows==[[3,4,4],[4,4,5],[4,5,4]] and d['counts']==[4,4]
    fig,ax=plt.subplots(figsize=(6.95,2.52))
    ax.set_xlim(0,20);ax.set_ylim(0,6.65);ax.axis('off')
    ink='#122D42';teal='#006960';pale='#E1F2EF';grey='#526572';rust='#9D3A14'
    def label(x,y,s,c=ink,**kw):
        ax.text(x,y,s,color=c,va='center',**kw)
    label(.05,6.18,'(a)   Compatible rectangles',weight='bold',size=8.7)
    label(10.27,6.18,'(b)   Counts for each list',weight='bold',size=8.7)
    for x,s in [(.2,'Origin (x, y)'),(6.6,'A'),(7.85,'B'),(9.1,'C')]:
        label(x,5.25,s,grey,ha=('center' if x>1 else 'left'),weight='bold')
    for x,s in zip([11.55,14.55,17.55],['A','B','C']):
        label(x+1.05,5.25,s,grey,weight='bold',ha='center')
    for i,rec in enumerate(d['states']+[[4,4,4]]):
        y=[4.33,3.35,2.37,1.14][i]
        color=teal if i==1 else rust if i==3 else ink
        if i==1:ax.add_patch(Rectangle((0,y-.445),19.95,.89,color=pale,zorder=0))
        label(.2,y,'(%d, %d)'%tuple(rec[3:5]) if i<3 else 'No rectangle',color,weight='bold' if i in (1,3) else 'normal')
        for j,k in enumerate(rec[:3]):
            label(6.6+j*1.25,y,str(k),color,ha='center',weight='bold' if i in (1,3) else 'normal')
            for n in range(5):
                x=11.55+3*j+n*.43
                ax.add_patch(Rectangle((x,y-.21),.355,.42,fc=color if n<k else 'white',ec=color,lw=.48))
        label(10.76,y,('I','II','III','–')[i],color,ha='center')
    for y in [4.85,1.77]:ax.plot([0,19.94],[y,y],color='#9aabb5',lw=.6)
    label(.2,.26,'Recorded counts  A = B = 4',teal,weight='bold',size=8)
    label(10.32,.26,'IoU thresholds  0.50  to  0.70',grey,size=7.8)
    fig.subplots_adjust(left=.005,right=.995,top=1,bottom=.01)
    fig.savefig(path,metadata={'Title':'Common rectangles on ADL-Rundle-6, frame 98','CreationDate':None})
if __name__=='__main__':draw(sys.argv[1])

