"""Verify pinned, third-party TUD files and construct a separate overlap packet and answer archive."""
import argparse
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from urllib.request import urlopen

from export_mot import area, best, normalized, overlap, save

ROOT = Path(__file__).resolve().parent
LENGTH = {"TUD-Campus": 71, "TUD-Stadtmitte": 179}


def read_source(root, item, download):
    p = root / item["seq"] / (item["kind"] + ".txt")
    if not p.exists() and download:
        url = f'https://raw.githubusercontent.com/{item["repo"]}/{item["ref"]}/{item["path"]}'
        with urlopen(url, timeout=30) as reply:
            data = reply.read()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Digest mismatch: {url}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    if hashlib.sha256(p.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Different source file: {p}")
    result = {n: [] for n in range(1, LENGTH[item["seq"]]+1)}
    with p.open(encoding="ascii", newline="") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            n, track = int(row[0]), int(row[1])
            score = Fraction(row[6])
            box = normalized(row, 640, 480)
            if box is not None and (item["kind"] != "gt" or score > 0):
                result[n].append((track, score, box))
    if item["kind"] == "det":
        for entries in result.values():
            entries.sort(key=lambda t: -t[1])
    return result


def convert(raw, dest, download):
    manifest = json.loads((ROOT/"transfer_sources.json").read_text())
    bank = {(r["seq"],r["kind"]):read_source(raw, r, download) for r in manifest}
    frames, cards, info = [], [], []
    for seq, length in LENGTH.items():
        for n in range(2, length+1):
            key = f"{seq}/{n}"
            anchors = [b for _, _, b in bank[seq,"det"][n-1][:20]]
            first = [b for _, _, b in bank[seq,"det"][n][:20]]
            second = [b for _, _, b in bank[seq,"test"][n][:20]]
            targets = []
            for j, (track, _, rect) in enumerate(bank[seq,"gt"][n]):
                values = []
                for anchor in anchors:
                    i, u = overlap(rect, anchor)
                    values.append((200*i + u)//(2*u))
                targets.append({"area":area(rect), "values":values})
                cards.append({"key":key, "j":j, "track":track, "rect":rect,
                              "a":best(rect,first), "b":best(rect,second)})
            frames.append({"group":"TUD", "sequence":seq, "key":key, "width":640, "height":480,
                           "min_side":1, "anchors":anchors, "first":first, "second":second, "targets":targets})
            info.append({"sequence":seq,"key":key,"targets":len(targets)})
    assert len(frames) == 248
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/"packet.json",{"scale":100,"frames":frames})
    save(dest/"custodian.json",cards)
    save(dest/"frames.json",info)
    print(f"Exported all {len(frames)} eligible frames in two separate videos.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--download",action="store_true",help="Fetch missing files from the pinned public repositories.")
    args = parser.parse_args()
    convert(args.raw,args.destination,args.download)
