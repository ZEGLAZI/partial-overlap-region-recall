"""Verify participant-entered logs against the counterbalanced task schedules and source geometry."""
import argparse
import json
import re
from pathlib import Path

from pilot import build_tasks, PILOT_VERSION, POLICIES
from replay import decision, signed, write_csv


def require(condition, message):
    if not condition:
        raise ValueError(message)


def elapsed_ms(value):
    require(type(value) is int and value >= 0, "Invalid millisecond count")
    return value


def score(log, tasks, *, test_fixture=False):
    eligible_mode="qa" if test_fixture else "participant"
    require(log["version"] == PILOT_VERSION and log["mode"] == eligible_mode,
            "Only participant-mode logs from this protocol are eligible; QA and simulations are excluded.")
    require(log["consent"] is True and log["trainingPassed"] is True, "Missing consent or practice")
    allocation=log["allocation"]
    require(type(allocation) is int and allocation in (0,1,2), "Unknown allocation")
    session=log["session"]
    require(isinstance(session,str) and re.fullmatch(r"[a-f0-9]{24}",session), "Invalid session ID")
    blocks=log["blocks"]
    require(len(blocks)<=len(tasks) and isinstance(log["complete"],bool), "Invalid session length")
    if log["complete"]:
        require((log["attested"] is True or test_fixture) and len(blocks)==9, "Missing participant confirmation or tasks")
    rows=[]
    for pos,b in enumerate(blocks):
        t=tasks[pos]
        policy=POLICIES[(t["round"]+t["seq"]+allocation)%3]
        require((b["index"],b["key"],b["policy"])==(pos,t["key"],policy),"Unexpected block assignment")
        cards={c["j"]:c for c in t["cards"]}
        q=t["orders"][policy]
        lo,hi=t["low"],t["high"]
        checks=0
        last_active=last_wall=0
        failures=0
        first_attempts={}
        def ended():
            return checks==len(q) if policy=="exhaustive" else decision(lo,hi) is not None
        for event in b["events"]:
            require(not ended() and checks<len(q) and event["j"]==q[checks],"Unexpected target or late answer")
            c=cards[q[checks]]
            direct=2*int(2*c["a"]["i"]>=c["a"]["u"])+int(2*c["b"]["i"]>=c["b"]["u"])
            answer=event["answer"]
            require(type(answer) is int and answer in range(4), "Invalid pair decision")
            require(event["correct"] is (answer==direct),"Incorrect response flag")
            active,wall=elapsed_ms(event["activeMs"]),elapsed_ms(event["wallMs"])
            require(active>=last_active and wall>=last_wall and active<=wall+5,"Inconsistent event clocks")
            last_active,last_wall=active,wall
            first_attempts.setdefault(c["j"],answer==direct)
            if answer!=direct:
                failures+=1
                continue
            val=signed(answer)
            lo+=val-c["lo"]
            hi-=c["hi"]-val
            checks+=1
        require(b["checks"]==checks and (b["lo"],b["hi"])==(lo,hi),"Inconsistent bounds or count")
        require(isinstance(b["done"],bool) and b["done"]==ended(),"Inconsistent stopping decision")
        require(b["done"] or pos==len(blocks)-1,"Unfinished task followed by another")
        require(b["result"]==(decision(lo,hi) if b["done"] else None),"Inconsistent reported ordering")
        if b["done"]:
            actual=sum(int(2*c["a"]["i"]>=c["a"]["u"])-int(2*c["b"]["i"]>=c["b"]["u"]) for c in cards.values())
            require(b["result"]==decision(actual,actual),"Certificate disagrees with hidden annotations")
        active,wall=elapsed_ms(b["activeMs"]),elapsed_ms(b["wallMs"])
        require(active>=last_active and wall>=last_wall and active<=wall+5,"Inconsistent block clocks")
        breaks=b["breaks"]
        past=past_active=0
        paused=False
        has_reload=False
        for br in breaks:
            wall_at,active_at=elapsed_ms(br["wallMs"]),elapsed_ms(br["activeMs"])
            require(past<=wall_at<=wall and past_active<=active_at<=active and active_at<=wall_at+5,"Invalid break time")
            past,past_active=wall_at,active_at
            action=br["action"]
            if action=="pause":
                require(not paused and br.get("reason") in {"manual","hidden","pagehide","export"},"Invalid pause")
                paused=True
            elif action=="resume":
                require(paused,"Resume without pause")
                paused=False
            elif action=="reload":
                paused=True
                has_reload=True
            else:
                raise ValueError("Invalid break action")
        require(b["timingValid"] is (not has_reload),"Interrupted block clock flag differs")
        require(not b["done"] or not paused,"Completed while paused")
        eligible=bool(not test_fixture and log["complete"] and log["attested"] and b["done"] and not has_reload)
        rows.append(dict(session=session,allocation="ABC"[allocation],frame=t["key"],method=policy,
                         complete_session=log["complete"],complete_block=b["done"],valid_timing=eligible,
                         panel_targets=t["n"],checked=checks,attempts=len(b["events"]),wrong_attempts=failures,
                         first_attempts=len(first_attempts),first_correct=sum(first_attempts.values()),
                         active_seconds=active/1000 if eligible else "",elapsed_seconds=wall/1000 if eligible else "",
                         pauses=sum(e["action"]=="pause" for e in breaks),result=b["result"]))
    require(log["complete"]==(len(rows)==9 and all(r["complete_block"] for r in rows)),"Invalid completion flag")
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs",nargs="+",type=Path)
    parser.add_argument("--out",required=True,type=Path,help="New directory for checked per-block and per-reader CSV files")
    args=parser.parse_args()
    tasks=build_tasks()
    seen=set()
    all_rows=[]
    for path in args.logs:
        log=json.loads(path.read_text(encoding="utf-8-sig"))
        require(log["session"] not in seen,"Duplicate session ID")
        all_rows.extend(score(log,tasks))
        seen.add(log["session"])
    require(all_rows,"No started blocks were supplied")
    args.out.mkdir(parents=True,exist_ok=False)
    write_csv(args.out/"reader_blocks.csv",all_rows)
    summary=[]
    for session in sorted(seen):
        for policy in POLICIES:
            rows=[r for r in all_rows if r["session"]==session and r["method"]==policy]
            timed=[r for r in rows if r["valid_timing"]]
            summary.append(dict(session=session,method=policy,started=len(rows),timed=len(timed),
                checks=sum(r["checked"] for r in timed),wrong_attempts=sum(r["wrong_attempts"] for r in timed),
                first_correct=sum(r["first_correct"] for r in timed),first_attempts=sum(r["first_attempts"] for r in timed),
                active_seconds=round(sum(r["active_seconds"] for r in timed),3) if timed else "",
                elapsed_seconds=round(sum(r["elapsed_seconds"] for r in timed),3) if timed else ""))
    write_csv(args.out/"reader_summary.csv",summary)
    print(f"Verified {len(seen)} submitted session(s), {len(all_rows)} blocks; "
          f"{sum(r['valid_timing'] for r in all_rows)} eligible for descriptive timing.")


if __name__=="__main__":
    main()
