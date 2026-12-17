"""Rebuild the disjoint MOT17 panel and verify the conversion on all earlier frames."""
import argparse
import configparser
import csv
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "experiment" / "precision_inputs"
MOT_SHA = "0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9"


def save(path, data):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, separators=(",", ":"), ensure_ascii=True)
        stream.write("\n")


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def normalized(row, width, height):
    x, y, w, h = (Fraction(value) for value in row[2:6])
    edges = [x - 1, y - 1, x - 1 + w, y - 1 + h]
    rect = [max(0, min(limit, (2*v.numerator + v.denominator) // (2*v.denominator)))
            for v, limit in zip(edges, (width, height, width, height))]
    return rect if rect[0] < rect[2] and rect[1] < rect[3] else None


def overlap(target, box):
    i = intersection(target, box)
    return i, area(target) + area(box) - i


def best(target, boxes):
    winning = {"box": None, "i": 0, "u": area(target)}
    for box in boxes:
        i, u = overlap(target, box)
        if winning["box"] is None or i * winning["u"] > winning["i"] * u:
            winning = {"box": box, "i": i, "u": u}
    return winning


def codes(card):
    return [2 * int(q * card["a"]["i"] >= p * card["a"]["u"]) +
            int(q * card["b"]["i"] >= p * card["b"]["u"]) for p, q in ((1, 2), (7, 10))]


def rows(zf, name, frames):
    with zf.open(name) as binary:
        for row in csv.reader(io.TextIOWrapper(binary, encoding="ascii")):
            if row and int(row[0]) in frames:
                yield row


def convert(archive, destination, previous_dir=OLD):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != MOT_SHA:
        raise ValueError("Unexpected official MOT17 archive")
    previous = {f["key"]: f for f in json.loads((previous_dir/"overlap_100.json").read_text())["frames"]
                if f["group"] == "MOT17"}
    earlier_truth = {(r["key"], r["j"]): r["codes"]
                     for r in json.loads((previous_dir/"direct_decisions.json").read_text()) if r["group"] == "MOT17"}
    records, custody, panel = [], [], []
    seen_previous = set()
    with ZipFile(archive) as zf:
        seq_files = sorted(p for p in zf.namelist() if p.startswith("train/") and p.endswith("-DPM/seqinfo.ini"))
        assert len(seq_files) == 7
        for name in seq_files:
            base = name.removesuffix("-DPM/seqinfo.ini")
            seq = base.split("/")[-1]
            config = configparser.ConfigParser()
            config.read_string(zf.read(name).decode())
            width, height, length = [config["Sequence"].getint(k) for k in ("imWidth","imHeight","seqLength")]
            old = [1 + (2*j+1)*length//10 for j in range(5)]
            fresh = [1 + (4*j+1)*length//20 for j in range(5)]
            assert len(set(old + fresh)) == 10
            frames = set(old + fresh)
            boxes_by_method = []
            for method in ("DPM", "FRCNN", "SDP"):
                scored = {n: [] for n in frames}
                for row in rows(zf, base + "-" + method + "/det/det.txt", frames):
                    box = normalized(row, width, height)
                    if box is not None:
                        scored[int(row[0])].append((Fraction(row[6]), box))
                boxes_by_method.append({n: [box for _, box in sorted(entries, key=lambda x: -x[0])[:20]]
                                        for n, entries in scored.items()})
            gt = {n: [] for n in frames}
            entry = base + "-DPM/gt/gt.txt"
            assert all(zf.read(base + "-" + m + "/gt/gt.txt") == zf.read(entry) for m in ("FRCNN", "SDP"))
            for row in rows(zf, entry, frames):
                box = normalized(row, width, height)
                if (int(row[6]), int(row[7])) == (1, 1) and box is not None:
                    gt[int(row[0])].append((int(row[1]), box))
            for n in sorted(frames):
                key = f"{seq}/{n}"
                anchors, a, b = [m[n] for m in boxes_by_method]
                targets, answers = [], []
                for j, (track, rect) in enumerate(gt[n]):
                    values = []
                    for anchor in anchors:
                        i, u = overlap(rect, anchor)
                        values.append((200*i + u) // (2*u))
                    targets.append({"area": area(rect), "values": values})
                    answers.append({"key": key, "j": j, "track": track, "rect": rect,
                                    "a": best(rect, a), "b": best(rect, b)})
                frame = {"group":"MOT17", "sequence":seq, "key":key, "width":width, "height":height,
                         "min_side":1, "anchors":anchors, "first":a, "second":b, "targets":targets}
                if n in old:
                    assert frame == previous[key] and all(codes(c) == earlier_truth[key,c["j"]] for c in answers)
                    seen_previous.add(key)
                else:
                    assert key not in previous
                    records.append(frame)
                    custody.extend(answers)
                    panel.append({"sequence":seq,"bin":fresh.index(n),"key":key,"targets":len(targets)})
    assert seen_previous == set(previous) and len(earlier_truth) == 707 and len(records) == 35
    destination.mkdir(parents=True, exist_ok=True)
    save(destination/"packet.json", {"scale": 100, "frames":records})
    save(destination/"custodian.json", custody)
    save(destination/"frames.json", panel)
    print(f"Verified the earlier 35 frames and 707 responses; exported {len(records)} disjoint frames.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.archive, args.destination)
