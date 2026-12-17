"""Generate the manuscript table rows from the per-video replay outputs."""
from pathlib import Path
import argparse
import csv

ROOT=Path(__file__).resolve().parent


def write_rows(path, rows):
    with path.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(" & ".join(map(str,row))+r" \\"+"\n")


def label(scope):
    return {"Pooled-MOT17":"MOT17, pooled","Pooled-TUD":"TUD, pooled"}.get(scope,scope)


def interval(row,low="low",high="high"):
    return r"\(["+row[low]+","+row[high]+r"]\)"


def create(results, output):
    with (results/"sequences.csv").open(newline="",encoding="utf8") as f:
        data=list(csv.DictReader(f))
    with (results/"budgets.csv").open(newline="",encoding="utf8") as f:
        budgets=list(csv.DictReader(f))
    output.mkdir(parents=True,exist_ok=True)
    selected=[r for r in data if r["threshold"]=="1/2" and r["scope"] in
              ("Pooled-MOT17","TUD-Campus","TUD-Stadtmitte","Pooled-TUD")]
    write_rows(output/"review_main.tex",[
        [label(r["scope"]),r["targets"],r["gap"],interval(r),r["unresolved"],r["width"],r["file"],
         r["random50"]+" ("+r["random05"]+"--"+r["random95"]+")",r["oracle"]] for r in selected])
    write_rows(output/"review_video.tex",[
        [label(r["scope"]),{"1/2":"0.50","7/10":"0.70"}[r["threshold"]],r["targets"],r["gap"],interval(r),
         r["unresolved"],r["width"],r["file"],r["random50"]+" ("+r["random05"]+"--"+r["random95"]+")",
         r["oracle"],interval(r,"stop_low","stop_high")] for r in data])
    grouped=[]
    for cohort in ("MOT17","TUD"):
        for f in ("0.0","0.25","0.5","0.75","1.0"):
            cells=[]
            for t in ("1/2","7/10"):
                video=[r for r in budgets if r["cohort"]==cohort and r["threshold"]==t
                       and r["fraction"]==f and not r["scope"].startswith("Pooled-")]
                n=len(video)
                successes=sum(int(r["random_successes"]) for r in video)
                runs=sum(int(r["random_runs"]) for r in video)
                cells.extend([sum(int(r["width"]) for r in video),sum(int(r["file"]) for r in video),f"{successes}/{runs}"])
            grouped.append([cohort,int(100*float(f)),n,*cells])
    write_rows(output/"review_budget.tex",grouped)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    create(args.results,args.output)
