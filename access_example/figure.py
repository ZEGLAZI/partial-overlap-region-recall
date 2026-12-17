"""Typeset Fig. 5. Original PNGs are placed at native aspect ratio behind vector linework."""
from pathlib import Path
from io import BytesIO
from struct import unpack
import sys
import reportlab
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from check import HERE, example

fonts=Path(reportlab.__file__).resolve().parent/'fonts'
for font,file in [('Regular','Vera.ttf'),('Bold','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(font,str(fonts/file)))
INK='#112B3C'
FAINT='#48616B'
BOX='#05687A'
ANCHOR='#C34514'
WHITE='#FFFFFF'

def figure(path):
    examples=example()
    width,height=506,296
    body=BytesIO()
    c=canvas.Canvas(body,pagesize=(width,height),invariant=True,pageCompression=1)
    c.setTitle('Three pothole comparisons determined by the seventh reference box')
    c.setAuthor('Oussama Zeglazi')
    c.setSubject('Pothole Detection Datasets. Photographs by Rui Fan and colleagues, series 2.')
    def txt(x,y,text,size=9,col=INK,font='Regular',align='center'):
        c.setFillColor(HexColor(col))
        c.setFont(font,size)
        {'center':c.drawCentredString,'left':c.drawString,'right':c.drawRightString}[align](x,y,text)
    def line(x,y,w,h,anchor):
        c.saveState()
        # The white border separates the outlines from the photograph in print.
        for color,weight in [(WHITE,3.0),(ANCHOR if anchor else BOX,1.8)]:
            c.setStrokeColor(HexColor(color))
            c.setLineWidth(weight)
            if anchor:c.setDash([4.3,2.0],0)
            if h: c.rect(x,y,w,h,stroke=1,fill=0)
            else: c.line(x,y,x+w,y)
        c.restoreState()
    for px,name,anchor in [(113,'Candidate target',False),(267,'Seventh reference box',True)]:
        line(px,10,24,0,anchor)
        txt(px+29,7.2,name,8.5,INK,'Regular','left')
    for y,tag in [(180,'Six'),(53,'Seven')]:
        txt(20.8,y+24,tag,9.3,INK,'Bold')
        txt(20.8,y+12,'anchors',8.55)
    for i,d in enumerate(examples):
        num=d['frame']
        nativeW,nativeH=d['native']
        x=45+155*i
        w,h=150,99
        txt(x+w/2,284.5,'('+chr(97+i)+')  Frame '+num,9.7,INK,'Bold')
        allboxes=[d['anchor'],d['six_box'],d['seven_box'],d['original']]
        u0=min(a[0] for a in allboxes)*nativeW/1280
        v0=min(a[1] for a in allboxes)*nativeH/1282
        u1=max(a[2] for a in allboxes)*nativeW/1280
        v1=max(a[3] for a in allboxes)*nativeH/1282
        scale=max(w/nativeW,h/nativeH,min((w-25)/(u1-u0),(h-17)/(v1-v0)))
        dx=max(0,min(nativeW-w/scale,(u0+u1-w/scale)/2))
        dy=max(0,min(nativeH-h/scale,(v0+v1-h/scale)/2))
        def coords(b):
            return (x+scale*(b[0]*nativeW/1280-dx),
                    y+h-scale*(b[3]*nativeH/1282-dy),
                    scale*(b[2]-b[0])*nativeW/1280,
                    scale*(b[3]-b[1])*nativeH/1282)
        for tag,y in [('six',180),('seven',53)]:
            c.saveState()
            rect=c.beginPath()
            rect.rect(x,y,w,h)
            c.clipPath(rect,stroke=0,fill=0)
            c.drawImage(str(HERE/'photos'/(num+'.png')),x-scale*dx,y+h-scale*(nativeH-dy),
                        width=scale*nativeW,height=scale*nativeH)
            line(*coords(d[tag+'_box']),False)
            line(*coords(d['anchor']),True)
            c.restoreState()
            wording=['Both miss','Selective Search only','Disparity only','Both hit'][d[tag+'_code']]
            txt(x+1,y-11,wording,8.2,INK,'Regular','left')
            txt(x+w-1,y-11,f"{d[tag+'_intersection']:,} px",8.4,INK,'Bold','right')
        prior=d['six_interval']
        value=d['seven_interval'][0]
        txt(x+w/2,24.5,'['+str(prior[0])+', '+str(prior[1])+']  to  '+str(value),9,BOX,'Bold')
    c.showPage()
    c.save()
    embed_original_streams(body,path)


def embed_original_streams(body,path):
    # Reuse the losslessly compressed RGB streams as stored in the upstream PNGs.
    # Only the page clipping path changes the displayed extent. No image is resampled.
    import hashlib
    from PIL import Image
    from pypdf import PdfReader,PdfWriter
    from pypdf.generic import NameObject,NumberObject,DictionaryObject
    sources={}
    for file in sorted((HERE/'photos').glob('*.png')):
        raw=file.read_bytes()
        assert raw[24:29]==bytes([8,2,0,0,0])
        pos=8
        chunks=[]
        while pos<len(raw):
            n,=unpack('>I',raw[pos:pos+4])
            if raw[pos+4:pos+8]==b'IDAT': chunks.append(raw[pos+8:pos+8+n])
            pos+=12+n
        with Image.open(file) as im:
            sources[hashlib.sha256(im.tobytes()).digest()]=b''.join(chunks)
    reader=PdfReader(body)
    objs=reader.pages[0]['/Resources']['/XObject']
    assert len(objs)==len(sources)==3
    for name in objs:
        obj=objs[name]
        key=hashlib.sha256(obj.get_data()).digest()
        obj._data=sources[key]
        obj[NameObject('/Filter')]=NameObject('/FlateDecode')
        obj[NameObject('/DecodeParms')]=DictionaryObject({
           NameObject('/Predictor'):NumberObject(15),NameObject('/Colors'):NumberObject(3),
           NameObject('/Columns'):NumberObject(obj['/Width']),NameObject('/BitsPerComponent'):NumberObject(8)})
    writer=PdfWriter()
    writer.add_page(reader.pages[0])
    writer.add_metadata({k:str(v) for k,v in reader.metadata.items()})
    writer.write(path)

if __name__=='__main__':
    figure(Path(sys.argv[1]) if len(sys.argv)>1 else Path('Fig5.pdf'))

