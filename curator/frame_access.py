"""Exploratory count of frame accesses on the original, unmodified review orders."""
import csv
from pathlib import Path
from replay import ROOT, REPS, list_order, public_rows, quantile, write_csv


def frame_counts(targets):
    seen=set()
    previous=None
    loads=0
    for t in targets:
        if t.key!=previous:
            loads+=1
            previous=t.key
        seen.add(t.key)
    return loads,len(seen)


def calculate(results):
    with (results/"sequences.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    with (results/"random_counts.csv").open(newline="",encoding="utf-8") as f:
        samples={(r["scope"],r["threshold"],int(r["replicate"])):int(r["checks"]) for r in csv.DictReader(f)}
    out=[]
    for cohort,directory in (("MOT17","inputs"),("TUD","transfer")):
        pool,_=public_rows(ROOT/directory/"witnesses.json","1/2")
        for r in rows:
            if (r["cohort"],r["threshold"])!=(cohort,"1/2"):
                continue
            scope=r["scope"]
            targets=pool if scope.startswith("Pooled-") else [t for t in pool if t.key.split("/")[0]==scope]
            for method in ("width","file","random","exhaustive"):
                checks,loads,unique=[],[],[]
                for rep in range(REPS if method=="random" else 1):
                    if method=="random":
                        n=samples[scope,"1/2",rep]
                    elif method=="exhaustive":
                        n=len(targets)
                    else:
                        n=int(r[method])
                    q=list_order(targets,method,scope,"1/2",rep)[:n]
                    a,b=frame_counts(q)
                    assert b<=a<=n
                    checks.append(n);loads.append(a);unique.append(b)
                out.append(dict(scope=scope,method=method,orders=len(checks),checks50=quantile(checks,.5),
                    loads05=quantile(loads,.05),loads50=quantile(loads,.5),loads95=quantile(loads,.95),
                    distinct50=quantile(unique,.5)))
    write_csv(results/"frame_access.csv",out)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    calculate(p.parse_args().results)
