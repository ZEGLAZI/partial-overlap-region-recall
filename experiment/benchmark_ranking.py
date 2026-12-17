"""Compare two lists using only an overlap record. Usage: python benchmark_ranking.py packet.json --anchors 7"""
import argparse
import json
from pathlib import Path
from paired_rectangles import paired_rectangles

def evaluate(packet,n):
    if not isinstance(n,int) or n<0:
        raise ValueError('The prefix length must be a nonnegative integer')
    width,height=packet['width'],packet['height']
    p,q=packet['iou_fraction']
    result=[]
    for frame in packet['frames']:
        if n>len(frame['anchors']):
            raise ValueError('The requested prefix exceeds the available anchors')
        f=frame['anchors']
        query=(frame['first_list'],frame['second_list'])
        for j,target in enumerate(frame['targets']):
            measured=target['intersection_counts']
            if len(measured)!=len(f):
                raise ValueError('Each target must have one count per released anchor')
            w=paired_rectangles(width,height,packet['min_side'],target['area'],f[:n],measured[:n],*query,p,q)
            result.append((frame['key'],j,w))
    return result

def summarize(witnesses):
    lower=upper=0
    for _,_,witness in witnesses:
        diff=[(code//2)-(code%2) for code in witness]
        lower+=min(diff); upper+=max(diff)
    return dict(targets=len(witnesses),minimum_extra_hits=lower,maximum_extra_hits=upper)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet',type=Path)
    parser.add_argument('--anchors',type=int,required=True)
    parser.add_argument('--witnesses',type=Path)
    args=parser.parse_args()
    packet=json.loads(args.packet.read_text('utf8'))
    values=evaluate(packet,args.anchors)
    print(json.dumps(dict(first=packet['first_method'],second=packet['second_method'],anchors=args.anchors,
                         **summarize(values))))
    if args.witnesses:
        rows=[dict(key=k,target_index=i,patterns=[dict(first_hit=bool(code&2),second_hit=bool(code&1),
                       rectangle=list(map(int,w[code]))) for code in sorted(w)]) for k,i,w in values]
        args.witnesses.write_text(json.dumps(rows,indent=2)+'\n','utf8')
