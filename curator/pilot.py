"""Build the nine fixed reading tasks from verified MOT17 records."""
import argparse
import hashlib
import json
from pathlib import Path

from replay import PROTOCOL, ROOT, list_order, public_rows

POLICIES = ("width", "random", "exhaustive")
PILOT_VERSION = "CARD-MVA-reader-1"


def build_tasks():
    spec = PROTOCOL["human_pilot"]
    directory = ROOT/"inputs"
    panels = {(r["sequence"],r["bin"]):r["key"] for r in json.loads((directory/"frames.json").read_text())}
    frames = {f["key"]:f for f in json.loads((directory/"packet.json").read_text())["frames"]}
    answers = {(a["key"],a["j"]):a for a in json.loads((directory/"custodian.json").read_text())}
    targets, _ = public_rows(directory/"witnesses.json","1/2")
    tasks = []
    for r, bin_id in enumerate(spec["bins"]):
        for k in range(3):
            seq_id = (r+k)%3
            seq = spec["videos"][seq_id]
            key = panels[seq,bin_id]
            pool = [t for t in targets if t.key == key]
            take = sorted(pool, key=lambda t: hashlib.sha256(f"card-pilot-case-v1|{key}|{t.j}".encode()).digest())[:12]
            selected = sorted(take,key=lambda t:t.j)
            frame = frames[key]
            cards = []
            for t in selected:
                a = answers[t.identity]
                cards.append(dict(j=t.j,track=a["track"],rect=a["rect"],a=a["a"],b=a["b"],lo=t.low,hi=t.high))
            orders = {m:[t.j for t in list_order(selected,m,key,"1/2",0)] for m in POLICIES}
            tasks.append(dict(key=key,w=frame["width"],h=frame["height"],n=len(cards),round=r,seq=seq_id,
                              low=sum(t.low for t in selected),high=sum(t.high for t in selected),
                              cards=cards,orders=orders))
    assert len({t["key"] for t in tasks}) == 9
    for alloc in range(3):
        for field in ("round","seq"):
            for level in range(3):
                assert {(t["round"]+t["seq"]+alloc)%3 for t in tasks if t[field]==level} == {0,1,2}
    return tasks


def build_html(destination):
    template = (ROOT/"reader_template.html").read_text(encoding="utf-8")
    data = json.dumps(build_tasks(),ensure_ascii=True,separators=(",",":"))
    assert template.count("__TASKS_JSON__") == 1
    rendered = template.replace("__TASKS_JSON__",data).replace("__PILOT_VERSION__",PILOT_VERSION)
    with destination.open("w",encoding="utf-8",newline="\n") as f:
        f.write(rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html",type=Path)
    build_html(parser.parse_args().html)
