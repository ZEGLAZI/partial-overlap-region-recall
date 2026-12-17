"""Rebuild native proposals and evaluation boxes from the pinned public CrackForest release."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
REV = 'ed57c2d96754e6c7d105805cd29aeeb3a799f267'


def decode_annotation(data):
    lines = data.decode('latin1').splitlines()
    divider = lines.index('data')
    head, body = lines[:divider], lines[divider+1:]
    meta = dict(v.split(maxsplit=1) for v in head if v.strip())
    height, width = int(meta['height']), int(meta['width'])
    nlabels = int(meta['segments'])
    if not 2 <= nlabels < 255 or meta['format'].strip() != 'ascii cr':
        raise ValueError('Expected a labelled run-length annotation')
    labels = np.full((height,width),255,np.uint8)
    for row in body:
        if not row.strip():
            continue
        label, y, a, b = map(int,row.split())
        if not (0 <= label < nlabels and 0<=y<height and 0<=a<=b<width) or (labels[y,a:b+1]!=255).any():
            raise ValueError('Invalid or overlapping labelled run')
        labels[y,a:b+1] = label
    if np.any(labels==255):
        raise ValueError('Image not completely labelled')
    return (labels != 0).astype(np.uint8)


def components(mask):
    _,_,stats,_ = cv2.connectedComponentsWithStats(mask,connectivity=8)
    boxes = []
    for x,y,w,h,n in stats[1:].tolist():
        if min(w,h)>=13:
            boxes.append((n,[x,y,x+w,y+h]))
    return [b for _,b in sorted(boxes,key=lambda row:(-row[0], row[1]))],len(stats)-1


def build(archive, output, manifest):
    if cv2.__version__ != '4.12.0' or not hasattr(cv2,'ximgproc'):
        raise ValueError('Use opencv-contrib-python-headless==4.12.0.88')
    cv2.setNumThreads(1)
    with ZipFile(archive) as z:
        masks = sorted(k for k in z.namelist() if '/seg/' in k and k.endswith('.seg'))
        if len(masks)!=118:
            raise ValueError('Unexpected annotated set')
        checks, frames = {}, []
        for path in masks:
            ident=PurePosixPath(path).stem
            prefix=path.split('/seg/')[0]
            rgb=prefix+'/image/'+ident+'.jpg'
            raw, annotation = z.read(rgb),z.read(path)
            for f, data in ((rgb,raw),(path,annotation)):
                checks[f[len(prefix)+1:]]=hashlib.sha256(data).hexdigest()
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            height,width=image.shape[:2]
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            cv2.setRNGSeed(53053)
            ss=cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
            ss.setBaseImage(image)
            ss.switchToSelectiveSearchFast()
            anchors=[[x,y,x+w,y+h] for x,y,w,h in np.asarray(ss.process()).reshape(-1,4)[:20].tolist()]
            kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31))
            dark=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,kernel)
            _,dark=cv2.threshold(dark,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            edges=cv2.Canny(gray,50,150,apertureSize=3,L2gradient=False)
            lists=[components(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))[0][:20]
                   for m in (dark,edges)]
            labels=decode_annotation(annotation)
            assert labels.shape == (height,width)
            truth, n_all=components(labels)
            frames.append(dict(group='CFD',sequence='CrackForest',key='CFD/'+ident,width=width,height=height,
                               min_side=13,anchors=anchors,first=lists[0],second=lists[1],gt=truth,
                               annotated_components=n_all))
    expected=ROOT/'precision_inputs/crackforest_assets_sha256.json'
    if expected.exists() and json.loads(expected.read_text('utf8')) != checks:
        raise ValueError('Source asset differs from the release checked for this study')
    manifest.write_text(json.dumps(checks,indent=2,sort_keys=True)+'\n','utf8')
    output.write_text(json.dumps(frames,separators=(',',':'))+'\n','utf8')
    print(len(frames),'images;',sum(f['annotated_components'] for f in frames),'raw components;',
          sum(len(f['gt']) for f in frames),'eligible',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_zip',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('sha_manifest',type=Path)
    args=parser.parse_args()
    build(args.source_zip,args.output,args.sha_manifest)
