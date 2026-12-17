"""Owner application. One transaction per sequence. Counts are returned, never boxes."""
from pathlib import Path
import json,sys
from reply import count
from public import rows

def assess(plans,owner):
    result={}
    for s,(L,U,schedule) in plans.items():
        trace=[]
        for i,l,u in schedule:
            if L>0 or U<0 or L==U:break
            a,c=owner(i)
            d=a-c;assert l<=d<=u
            L+=d-l;U+=d-u;trace.append(i)
        assert L>0 or U<0 or L==U
        result[s]=(len(trace),L,U)
    return result
def load(d):
    truth=json.loads((d/'private.json').read_text())
    queries=json.loads((d/'queries.json').read_text())
    byseq={};Q=[]
    for f,q in zip(json.loads((d/'record.json').read_text()),queries,strict=True):
        assert f['key']==q['key']
        for t in f['targets']:
            byseq.setdefault(f['sequence'],[]).append(len(Q))
            Q.append((q['A'],q['B2']))
    assert len(truth)==len(Q)
    def owner(i):
        g=truth[i]
        a,c=Q[i]
        return count(g,a),count(g,c)
    return owner,byseq
def direct(owner,byseq):
    totals={}
    for s,idx in byseq.items():
        gap=0
        for i in idx:
            a,c=owner(i);gap+=a-c
        totals[s]=gap
    return totals
if __name__=='__main__':
    d=Path(sys.argv[1]);plan=json.loads(Path(sys.argv[2]).read_text())
    print(assess(plan,load(d)[0]))
