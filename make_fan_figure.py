"""Rebuild the three fixed external examples from raw public RGB and the archived decisions."""
import argparse
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiment'))
from selection import overlap, padded
from prefix_schedule import saved_lists

CYAN='#007F86'
ORANGE='#CA4F19'


def stroke(draw,rect,colour,dashed,width):
    a,b,c,d=rect
    for (x,y),(u,v) in [((a,b),(c,b)),((c,b),(c,d)),((c,d),(a,d)),((a,d),(a,b))]:
        if not dashed:
            draw.line((x,y,u,v),fill=colour,width=width)
            continue
        length=max(abs(u-x),abs(v-y),1)
        for i in range(0,int(length),3*width):
            f,g=i/length,min(i+2*width,length)/length
            draw.line((x+(u-x)*f,y+(v-y)*f,x+(u-x)*g,y+(v-y)*g),fill=colour,width=width)


def draw_image(pdf,im,view,x,y,width,height,gt,pred):
    part=im.crop(view)
    a,b,c,d=view
    factor=min(width/part.width,height/part.height)
    w,h=part.width*factor,part.height*factor
    scale=3.0
    tile=part.resize((round(w*scale),round(h*scale)),Image.Resampling.LANCZOS)
    line=ImageDraw.Draw(tile)
    for rect,col,dashed in [(gt,CYAN,False),(pred,ORANGE,True)]:
        if rect is not None:
            xy=(np.asarray(rect)-[a,b,a,b])*factor*scale
            stroke(line,xy.tolist(),col,dashed,4)
    stream=BytesIO()
    tile.save(stream,format='JPEG',quality=93)
    stream.seek(0)
    pdf.drawImage(ImageReader(stream),x+(width-w)/2,y+(height-h)/2,w,h)


def make(source):
    g=np.load(ROOT/'experiment/external/fan_geometry.npz')
    b=np.load(ROOT/'experiment/external/fan_candidates.npz')
    rec=saved_lists(ROOT/'experiment/results/fan_ids.npz')
    pdf=canvas.Canvas(str(ROOT/'figures/fan_camera.pdf'),pagesize=(490,241),pageCompression=1)
    pdf.setTitle('Localization in the first frame of each public pothole series')
    for index in np.flatnonzero(g['frame']==1):
        s=int(g['series'][index]); key=f'dataset{s}_01'
        im=Image.open(source/f'dataset{s}/rgb/01.png').convert('RGB')
        gt=g['boxes'][slice(*g['offsets'][index:index+2])]
        largest=np.prod(gt[:,2:]-gt[:,:2],axis=1).argmax()
        all_boxes=padded(b['boxes'][index],-1)[rec[key,'joint'][1]]
        ov=overlap(all_boxes,gt[largest:largest+1])[:,0]
        best=int(ov.argmax()); hit=float(ov[best])
        ratio=np.array([im.width/1280,im.height/1282]*2)
        target=gt[largest]*ratio
        pred=all_boxes[best]*ratio if hit>0 else None
        union=target if pred is None else np.r_[np.minimum(target[:2],pred[:2]),np.maximum(target[2:],pred[2:])]
        centre=(union[:2]+union[2:])/2
        delta=union[2:]-union[:2]
        w=max(180,1.35*delta[0],1.35*delta[1]*1.65); h=w/1.65
        x1=int(max(0,min(im.width-w,centre[0]-w/2))); y1=int(max(0,min(im.height-h,centre[1]-h/2)))
        view=(x1,y1,min(im.width,round(x1+w)),min(im.height,round(y1+h)))
        x=4+(s-1)*163
        pdf.setFillColor(HexColor('#20282B'));pdf.setFont('Helvetica-Bold',10)
        pdf.drawString(x+2,226,f'Series {s}')
        draw_image(pdf,im,(0,0,im.width,im.height),x,127,158,94,target,pred)
        draw_image(pdf,im,view,x,29,158,94,target,pred)
        pdf.setFont('Helvetica',8)
        pdf.drawString(x+2,18,'Best box IoU %.2f'%hit + (f'  (rank {best+1}/20)' if hit>0 else ''))
    pdf.setFont('Helvetica',8)
    pdf.setStrokeColor(HexColor(CYAN));pdf.setLineWidth(2);pdf.line(6,5,21,5)
    pdf.drawString(25,2,'Reference box')
    pdf.setStrokeColor(HexColor(ORANGE));pdf.setDash(4,2);pdf.line(137,5,152,5)
    pdf.drawString(156,2,'Best overlap among 20 outputs')
    pdf.showPage();pdf.save()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    make(p.parse_args().source)
