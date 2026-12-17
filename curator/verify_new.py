"""Reproduce the two review panels offline, optionally with a second implementation."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from replay import ROOT, evaluate
from frame_access import calculate
from paper_tables import create

PAPER = ROOT.parent
sys.path.insert(0,str(PAPER/"verification"))
from verify_records import decision, line, measurement, pixels


def verify_masks(directory, rows):
    packet=json.loads((directory/"packet.json").read_text())
    cards={(c["key"],c["j"]):c for c in json.loads((directory/"custodian.json").read_text())}
    indexed={(r["key"],r["j"],r["threshold"]):r for r in rows}
    assert len(indexed)==len(rows)
    tasks=[]
    witnesses=0
    for f in packet["frames"]:
        assert set(f)=={"group","sequence","key","width","height","min_side","anchors","first","second","targets"}
        for j,t in enumerate(f["targets"]):
            assert set(t)=={"area","values"}
            a=cards.pop((f["key"],j))
            for p,q in ((1,2),(7,10)):
                r=indexed.pop((f["key"],j,f"{p}/{q}"))
                mask=0
                truth=2*decision(a["rect"],f["first"],p,q)+decision(a["rect"],f["second"],p,q)
                assert r["sequence"]==f["sequence"] and str(truth) in r["witnesses"]
                for code,box in r["witnesses"].items():
                    assert 0<=box[0]<box[2]<=f["width"] and 0<=box[1]<box[3]<=f["height"]
                    assert pixels(box)==t["area"]
                    assert [measurement(anchor,box,100) for anchor in f["anchors"]]==t["values"]
                    assert 2*decision(box,f["first"],p,q)+decision(box,f["second"],p,q)==int(code)
                    mask|=1<<int(code)
                    witnesses+=1
                tasks.append((line(f,t,100,p,q,False),mask))
    assert not cards and not indexed
    return tasks,witnesses


def run(engine=None,runtime=None):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    masks=[]
    total_witnesses=0
    with tempfile.TemporaryDirectory() as name:
        temp=Path(name)
        solver=temp/"solver"
        solver.mkdir()
        for script in ("precision_evaluate.py","precision_geometry.py","paired_rectangles.py","rectangle_geometry.py"):
            shutil.copyfile(PAPER/"experiment"/script,solver/script)
        generated={}
        for directory in ("inputs","transfer"):
            public=solver/"packet.json"
            shutil.copyfile(ROOT/directory/"packet.json",public)
            result=temp/(directory+"_witnesses.json")
            subprocess.run([sys.executable,"-B",str(solver/"precision_evaluate.py"),str(public),str(result),"--workers","2"],
                           cwd=solver,check=True)
            rows=json.loads(result.read_text())
            assert rows==json.loads((ROOT/directory/"witnesses.json").read_text())
            generated[directory]=result
            batch,checked=verify_masks(ROOT/directory,rows)
            masks.extend(batch)
            total_witnesses+=checked
        evaluate(temp/"replay",generated)
        calculate(temp/"replay")
        for p in (temp/"replay").glob("*.csv"):
            assert p.read_bytes()==(ROOT/"results"/p.name).read_bytes(),p.name
        create(temp/"replay",temp/"tables")
        for p in (temp/"tables").glob("*.tex"):
            assert p.read_bytes()==(PAPER/"tables"/p.name).read_bytes(),p.name
        if engine is not None:
            data, answer=temp/"geometry.txt",temp/"output.txt"
            data.write_text("\n".join(t[0] for t in masks)+"\n",encoding="ascii")
            cmd=([runtime] if runtime else [])+[str(engine.resolve()),str(data),str(answer)]
            subprocess.run(cmd,check=True)
            calculated=[tuple(map(int,s.split())) for s in answer.read_text().splitlines()]
            assert calculated==[(m,0) for _,m in masks]
        print(f"PASS. {len(masks)} decision sets; {total_witnesses} witness rectangles; "
              f"separate block solver {'checked' if engine else 'not requested'}.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",type=Path,help="Compiled verification/RectangleReference.cs implementation")
    parser.add_argument("--runtime",help="Optional executable prefix, for example mono")
    args=parser.parse_args()
    run(args.engine,args.runtime)
