"""Verify certificates independently on the released packets and the 849 CARD targets.

An external executable implementing RectangleReference.cs is passed on the command
line. The solver receives the geometry only. The archived results are compared
afterward. The optional prefix "mono" can be used on systems running Mono.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile
from collections import Counter

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"


def pixels(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def intersection(a, b):
    return (max(0, min(a[2], b[2]) - max(a[0], b[0])) *
            max(0, min(a[3], b[3]) - max(a[1], b[1])))


def measurement(a, b, d):
    n = intersection(a, b)
    if d == 0:
        return n
    union = pixels(a) + pixels(b) - n
    base, rem = divmod(d * n, union)
    return base + int(2 * rem >= union)


def decision(target, boxes, p, q):
    for box in boxes:
        inter = intersection(target, box)
        if q * inter >= p * (pixels(target) + pixels(box) - inter):
            return 1
    return 0


def load(name):
    return json.loads((EXP / name).read_text(encoding="utf8"))


def line(frame, target, d, p, q, count):
    anchors, first, second = (frame[k] for k in ("anchors", "first", "second"))
    fields = [frame["width"], frame["height"], frame["min_side"], target["area"],
              d, p, q, int(count), len(anchors), len(first), len(second)]
    for box, value in zip(anchors, target["values"], strict=True):
        fields.extend([*box, value])
    for box in [*first, *second]:
        fields.extend(box)
    return " ".join(map(str, fields))


def packet_trials():
    for d in (0, 100, 10):
        packet = load(f"precision_inputs/overlap_{d}.json")
        assert packet["scale"] == d
        truth = {(r["group"], r["key"], r["j"]): r["codes"]
                 for r in load("precision_inputs/direct_decisions.json")}
        archived = {(r["group"], r["key"], r["j"], r["threshold"]): r
                    for r in load(f"results/witnesses_{d}.json")}
        for f in packet["frames"]:
            for j, t in enumerate(f["targets"]):
                for i, (p, q) in enumerate(((1, 2), (7, 10))):
                    key = f["group"], f["key"], j, f"{p}/{q}"
                    r = archived.pop(key)
                    assert r["scale"] == d and r["sequence"] == f["sequence"]
                    mask = 0
                    for k, b in r["witnesses"].items():
                        assert all(type(v) is int for v in b)
                        assert 0 <= b[0] < b[2] <= f["width"] and 0 <= b[1] < b[3] <= f["height"]
                        assert min(b[2]-b[0], b[3]-b[1]) >= f["min_side"] and pixels(b) == t["area"]
                        assert [measurement(a,b,d) for a in f["anchors"]] == t["values"]
                        code = 2*decision(b, f["first"], p, q) + decision(b, f["second"], p, q)
                        assert code == int(k)
                        mask |= 1 << code
                    assert mask & (1 << truth[key[:3]][i])
                    yield line(f, t, d, p, q, False), (mask, 0), (*key, d), len(r["witnesses"])
        assert not archived


def card_trials():
    def read_rows(name):
        with (EXP / "results" / name).open(encoding="utf-8-sig", newline="") as s:
            return list(csv.DictReader(s))
    placements = {(r["key"], int(r["component"])): r for r in read_rows("anchor_prefix_regions.csv")
                  if r["group"] != "FAN" and r["anchors"] == "20"}
    direct = {(r["key"], int(r["component"])): int(r["actual"])
              for r in read_rows("rectangle_bound_regions.csv")
              if r["group"] != "FAN" and float(r["threshold"]) == 0.5}
    with np.load(EXP/"results/response_ids.npz", allow_pickle=False) as rec:
        indices = {(str(k), str(m)): b for k, m, b in zip(rec["keys"], rec["methods"], rec["ids"], strict=True)}
    with np.load(EXP/"inputs/candidate_banks.npz", allow_pickle=False) as bank:
        raw, gt, ptr = bank["boxes"], bank["gt"], bank["offsets"]
        for i,k0 in enumerate(bank["keys"]):
            k = str(k0)
            fold = int(bank["folds"][i]) if str(bank["groups"][i])=="B1" else -1
            dy = 3 if fold in (0,4) else 4
            boxes = np.clip(raw[i].astype("int64")+[-5,-dy,5,dy], 0, [1280,1282,1280,1282])
            f = dict(width=1280,height=1282,min_side=13, anchors=boxes[indices[k,"all60"]].tolist(),
                     first=boxes[indices[k,"joint"]].tolist(), second=[])
            for j,g in enumerate(gt[ptr[i]:ptr[i+1]].tolist()):
                r = placements.pop((k,j))
                assert decision(g, f["first"], 1, 2) == direct[k,j]
                t = dict(area=pixels(g), values=[intersection(a,g) for a in f["anchors"]])
                mask = {"hit":4, "miss":1, "ambiguous":5}[r["status"]]
                yield line(f, t, 0, 1, 2, True), (mask, int(r["compatible"])), ("CARD", k, j), 0
    assert not placements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--runtime", help="e.g. mono")
    args = parser.parse_args()
    trials = [*packet_trials(), *card_trials()]
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        inputs, outputs = work/"geometry.txt", work/"answer.txt"
        inputs.write_text("\n".join(t[0] for t in trials)+"\n", encoding="ascii")
        cmd = ([args.runtime] if args.runtime else [])+[str(args.engine.resolve()),str(inputs),str(outputs)]
        subprocess.run(cmd, check=True)
        answers = [tuple(map(int,s.split())) for s in outputs.read_text().splitlines()]
    status = Counter()
    witnesses = 0
    for (_, expected, key, n), actual in zip(trials, answers, strict=True):
        if actual != expected:
            raise ValueError(f"{key}: expected {expected}, computed {actual}")
        status["precision" if len(key)>3 else "counts"] += 1
        witnesses += n
    print(json.dumps(dict(packet_decision_sets=status["precision"],card_exact_counts_and_decisions=status["counts"],
                          independently_checked_witness_rectangles=witnesses), indent=2))


if __name__ == "__main__":
    main()

