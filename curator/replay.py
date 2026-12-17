"""Replay a fixed, annotation-blind review schedule with a separate answer key."""
import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from export_mot import codes

ROOT = Path(__file__).resolve().parent
PROTOCOL = json.loads((ROOT/"protocol.json").read_text())
THRESHOLDS = PROTOCOL["thresholds"]
REPS = PROTOCOL["random_repetitions"]


@dataclass(frozen=True)
class Target:
    key: str
    j: int
    low: int
    high: int

    @property
    def identity(self):
        return self.key, self.j

    @property
    def width(self):
        return self.high - self.low


def signed(code):
    return code//2 - code%2


def decision(low, high):
    if low > 0:
        return 1
    if high < 0:
        return -1
    if low == high == 0:
        return 0
    return None


def list_order(items, method, scope, threshold, replicate=0):
    if method == "exhaustive":
        return list(items)
    remaining = [r for r in items if r.width]
    if method == "file":
        return remaining
    if method == "width":
        return sorted(remaining, key=lambda r: -r.width)
    if method != "random":
        raise ValueError(method)
    prefix = f'{PROTOCOL["random_seed"]}|{scope}|{threshold}|{replicate}|'.encode()
    def order(row):
        token = f"{row.key}|{row.j}".encode()
        return hashlib.sha256(prefix+token).digest(), row.identity
    return sorted(remaining, key=order)


def open_until_order(ordered, low, high, truth, expected_gap):
    count = 0
    for r in ordered:
        if decision(low,high) is not None:
            break
        value = truth[r.identity]
        low += value - r.low
        high -= r.high - value
        count += 1
        assert low <= expected_gap <= high
    assert decision(low,high) == decision(expected_gap,expected_gap)
    return count, low, high


def oracle(items, truth, gap, low, high):
    if decision(low,high) is not None:
        return 0
    if gap == 0:
        return sum(r.width > 0 for r in items)
    if gap < 0:
        slack = high
        gains = [r.high - truth[r.identity] for r in items]
    else:
        slack = -low
        gains = [truth[r.identity] - r.low for r in items]
    for n, gain in enumerate(sorted(gains, reverse=True), start=1):
        slack -= gain
        if slack < 0:
            return n
    raise ValueError("Answer key cannot certify its own ordering")


def public_rows(path, threshold):
    with path.open(encoding="utf-8") as stream:
        witnesses = json.load(stream)
    targets, possible = [], {}
    for row in witnesses:
        if row["threshold"] != threshold:
            continue
        pair_codes = sorted(map(int,row["witnesses"]))
        values = list(map(signed,pair_codes))
        target = Target(row["key"],row["j"],min(values),max(values))
        assert row["scale"] == 100 and target.identity not in possible
        targets.append(target)
        possible[target.identity] = pair_codes
    return targets, possible


def write_csv(path, rows):
    with path.open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def quantile(values, q):
    return sorted(values)[math.ceil(q*len(values))-1]


def summarize(cohort, scope, threshold, targets, code_key):
    answers = {i:signed(c) for i,c in code_key.items()}
    left = sum(code_key[t.identity]//2 for t in targets)
    right = sum(code_key[t.identity]%2 for t in targets)
    gap = left-right
    low, high = sum(t.low for t in targets), sum(t.high for t in targets)
    assert low <= gap <= high
    n = len(targets)
    unresolved = sum(t.width > 0 for t in targets)
    optimum = oracle(targets,answers,gap,low,high)
    def replay(method, rep=0):
        order = list_order(targets,method,scope,threshold,rep)
        count, lower, upper = open_until_order(order,low,high,answers,gap)
        assert optimum <= count <= unresolved
        return count, lower, upper
    guided, final_low, final_high = replay("width")
    file_order = replay("file")[0]
    random_counts = [replay("random",rep)[0] for rep in range(REPS)]
    header = dict(cohort=cohort,scope=scope,threshold=threshold)
    summary = dict(**header, targets=n, first_hits=left, second_hits=right, gap=gap,
                   low=low, high=high, unresolved=unresolved, width=guided, file=file_order,
                   random05=quantile(random_counts,.05), random50=quantile(random_counts,.50),
                   random95=quantile(random_counts,.95), oracle=optimum,
                   exhaustive_uncertain=unresolved, exhaustive_all=n, stop_low=final_low, stop_high=final_high)
    budgets = []
    for quarters in range(5):
        budget = quarters*unresolved//4
        budgets.append(dict(**header,fraction=quarters/4,budget=budget,
                            width=int(guided<=budget), file=int(file_order<=budget),
                            random_successes=sum(c<=budget for c in random_counts),
                            random_runs=REPS))
    runs = [dict(**header,replicate=i,checks=c) for i,c in enumerate(random_counts)]
    return summary, budgets, runs


def evaluate(destination, witness_paths=None):
    summary, budgets, runs = [], [], []
    for cohort, directory in (("MOT17","inputs"),("TUD","transfer")):
        src = ROOT/directory
        custody = json.loads((src/"custodian.json").read_text())
        panels = json.loads((src/"frames.json").read_text())
        scope_names = sorted({f["sequence"] for f in panels})
        for k, threshold in enumerate(THRESHOLDS):
            witness_file = src/"witnesses.json" if witness_paths is None else witness_paths[directory]
            targets, possible = public_rows(witness_file,threshold)
            code_key = {(c["key"],c["j"]):codes(c)[k] for c in custody}
            assert len(custody) == len(code_key) == len(targets) == sum(row["targets"] for row in panels)
            assert code_key.keys() == possible.keys() and all(v in possible[key] for key,v in code_key.items())
            for scope in [*scope_names, "Pooled-"+cohort]:
                subset = targets if scope == "Pooled-"+cohort else [t for t in targets if t.key.split("/")[0]==scope]
                result, small, random = summarize(cohort,scope,threshold,subset,code_key)
                summary.append(result)
                budgets.extend(small)
                runs.extend(random)
    destination.mkdir(parents=True,exist_ok=True)
    write_csv(destination/"sequences.csv",summary)
    write_csv(destination/"budgets.csv",budgets)
    write_csv(destination/"random_counts.csv",runs)
    print(f"{len(summary)} video/panel comparisons, {len(runs)} random-order replays. All signs verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    evaluate(parser.parse_args().destination)
