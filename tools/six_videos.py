"""Rebuild the six-video comparison directly from 18 pinned public files.

Works without the evaluation archive. Only derived summaries are persisted.
The input cache and output directory must be outside this Git checkout.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reuse"
OUTPUTS = ("results.csv", "metric.csv", "history.csv", "ties.csv", "example.json")


def run(*args, **kw):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(args, check=True, env=env, **kw)


def py(script, *args, **kw):
    run(sys.executable, "-B", SRC / (script + ".py"), *args, **kw)


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def check_and_report(path):
    # Reference hashes identify the expected outputs without bundling the records.
    manifest = ROOT / "docs" / "six-videos.sha256"
    for line in manifest.read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        if name not in OUTPUTS:
            raise ValueError(f"Unknown output {name}")
        actual = hashlib.sha256((path / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{name} differs from the reference. Check Python, NumPy, SciPy and the inputs.")
    main = [row for row in rows(path/"history.csv")
            if row["earlier"] == "1" and row["stage"] == "checked"]
    controls = rows(path/"ties.csv")
    if len(main) != 6 or len(controls) != 6:
        raise ValueError("Expected six distinct video comparisons.")
    summary = []
    for row, control in zip(main, controls, strict=True):
        assert row["sequence"] == control["sequence"]
        assert row["pair_checks"] == control["pair_fixed"]
        assert row["joint_checks"] == control["joint_fixed"]
        summary.append({"sequence": row["sequence"], "N": int(row["N"]),
                        "first": int(row["retained"]), "fresh": int(row["fresh_checks"]),
                        "A_only": int(row["A_checks"]), "D2": int(row["pair_checks"]),
                        "Dt": int(control["bridge_fixed"]), "D": int(row["joint_checks"])})
    total = {"sequence": "Total"}
    total.update({key: sum(r[key] for r in summary) for key in list(summary[0])[1:]})
    with (path / "table10.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(total))
        writer.writeheader()
        writer.writerows(summary + [total])
    print("Second comparison, fixed order")
    print((path / "table10.csv").read_text(encoding="utf-8"))
    means = [v for v in rows(path/"results.csv") if v["metric"] == "avg"]
    controls = rows(path/"metric.csv")
    assert len(means) == len(controls) == 12
    print("Separate comparisons, common marginal-width order")
    for key in ("metric_matched", "separate_matched", "marginal_matched", "common_matched"):
        print(key, sum(int(t[key]) for t in controls))
    print("Checks saved against Dt:", total["Dt"] - total["D"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path, help="Cache for the upstream text files")
    parser.add_argument("--download", action="store_true", help="Fetch missing inputs from the pinned repositories")
    parser.add_argument("--out", required=True, type=Path, help="New directory for summary files")
    args = parser.parse_args()
    raw, out = args.raw.resolve(), args.out.resolve()
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("Use Python 3.11+ with assertions enabled.")
    if out.exists() or out == raw or out.is_relative_to(raw) or raw.is_relative_to(out):
        parser.error("Choose a new output directory separate from the input cache.")
    if any(v.is_relative_to(ROOT) for v in (raw, out)):
        parser.error("Keep the cache and results outside this repository.")
    if not args.download:
        files = json.loads((SRC / "sources.json").read_text(encoding="utf-8"))
        missing = [v for v in files if not (raw / v["seq"] / v["kind"]).is_file()]
        if missing:
            parser.error(f"{len(missing)} inputs missing. Supply the verified cache or add --download.")
    with tempfile.TemporaryDirectory(prefix="recall-six-") as tmp:
        base = Path(tmp)
        local = base/"evaluation"
        binary = base/"tools"
        binary.mkdir()
        # The export writes the overlap record before the new query lists exist.
        py("stage", raw, local, *(["--download"] if args.download else []))
        py("predict", local/"detections.json", local/"queries.json")
        with (local/"in.dat").open("wb") as stream:
            py("public", local, stdout=stream)
        for name, result in (("pairs", "states"), ("triple", "triples"), ("sweep", "masks")):
            exe = binary/name
            run(os.environ.get("CXX", "g++"), "-std=c++17", "-O3", SRC/(name+".cpp"), "-o", exe)
            with (local/"in.dat").open("rb") as src, (local/result).open("wb") as dst:
                run(exe, stdin=src, stdout=dst, cwd=binary)
        # Compare with the ground truth only after the independent geometric searches.
        for script in ("reply", "prepare_log", "results", "metric", "history"):
            py(script, local)
        with (local/"example.json").open("wb") as stream:
            py("example", local, stdout=stream)
        py("sensitivity", local, "17000")
        check_and_report(local)
        out.mkdir(parents=True, exist_ok=False)
        for name in (*OUTPUTS, "table10.csv"):
            shutil.copyfile(local/name, out/name)
    print("PASS. All five reference outputs verified.", out)


if __name__ == "__main__":
    main()
