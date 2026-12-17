"""Public side only. No path to an annotation file is needed."""
import json,sys,hashlib
from pathlib import Path
from itertools import chain
def rows(folder):
    frames=json.loads((folder/'record.json').read_text())
    queries=json.loads((folder/'queries.json').read_text())
    for f,q in zip(frames,queries,strict=True):
        assert f['key']==q['key'] and set(f)==set('key sequence width height targets anchors'.split())
        for j,t in enumerate(f['targets']):
            assert set(t)=={'values','area'}
            yield f,q,t,j
def emit(folder):
    for f,q,t,j in rows(folder):
        lists=[q[k] for k in ('A','B1','B2')]
        anchors=[[*a,v] for a,v in zip(f['anchors'],t['values'],strict=True)]
        print(f['width'],f['height'],t['area'],len(anchors),*map(len,lists),
              *chain.from_iterable(anchors),*chain.from_iterable(chain.from_iterable(lists)))
if __name__=='__main__':emit(Path(sys.argv[1]))
