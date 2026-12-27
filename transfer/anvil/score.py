"""Read Slurm accounting and verl logs. Never dispatch, alter or cancel a job."""
import csv
import datetime as dt
import hashlib
import json
import os
import re
import statistics as st
import subprocess
from pathlib import Path

STAGES = ("gen_s", "train_s", "other_s")
SCHED = ("tail", "sync", "sorted")
FIXED = {"22869958":("probe",1,None,0), "22869968":("smoke",1,"sync",4),
         "22869969":("timing",1,"sync",10),"22869970":("timing",1,"tail",10),
         "22869971":("timing",1,"sorted",10)}
LABELS = {"8b4":("holdout","8b-4gpu"),"4b4":("matched","4b-4gpu"),
          "4b2":("matched","4b-2gpu"),"17b2":("long","1.7b-2gpu")}


def point(d):
    g=d["timing_s/gen"]+d.get("timing_s/reward",0)
    t=sum(d.get("timing_s/"+k,0) for k in ("old_log_prob","ref","values","adv","update_critic","update_actor"))
    total=d["timing_s/step"]-d.get("timing_s/save_checkpoint",0)-d.get("timing_s/dump_rollout_generations",0)
    return dict(gen_s=g,train_s=t,other_s=total-g-t,total_s=total,
                attempted=d["tokens/attempted_response"],accepted=d["tokens/accepted_response"])


def read_metrics(directory):
    series, acc, pilot_clock = {}, {}, None
    for path in sorted(directory.glob("GRPO/*/metrics.*.jsonl")):
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                row=json.loads(line)
                d,i=row["data"],row["step"]
                if "timing_s/step" in d:
                    if i in series:
                        raise ValueError("Repeated step in one allocation: "+str(i))
                    series[i]=point(d)
                    if i==5 and row.get("logged_at_epoch"):
                        pilot_clock=(row["logged_at_epoch"],row.get("allocation_start_epoch"))
                for field,v in d.items():
                    if field.startswith("val-core/") and field.endswith("/acc/mean@1"):
                        acc[i]=v
    return series,acc,pilot_clock


def window(series,start,end):
    if not all(i in series for i in range(start,end+1)):
        return None
    return {k:st.mean(series[i][k] for i in range(start,end+1)) for k in series[start]}


def outcome(group,target):
    predictions=target["predictions"]
    report={"choice":target["choice"], "comparison":"incomplete"}
    if set(group)!=set(SCHED):
        return report
    if all(r["early"] for r in group.values()):
        actual={s:r["early"]["total_s"] for s,r in group.items()}
        report["early_measured_winner"]=min(SCHED,key=actual.get)
        report["early_ape_pct"]={s:100*abs(predictions[s]["total_s"]/actual[s]-1) for s in SCHED}
        report["early_excess_pct"]=100*(actual[target["choice"]]/min(actual.values())-1)
        fits={s:window(r["series"],3,5) for s,r in group.items()}
        gains={p:sum(x[p] for x in fits.values())/sum(x[p] for x in predictions.values()) for p in STAGES}
        corrected={s:sum(gains[p]*predictions[s][p] for p in STAGES) for s in SCHED}
        direct={s:st.median(group[s]["series"][i]["total_s"] for i in (3,4,5)) for s in SCHED}
        test={s:window(group[s]["series"],6,10)["total_s"] for s in SCHED}
        report["pilot"]={}
        for name,vals in (("phase",corrected),("median",direct)):
            pick=min(SCHED,key=vals.get)
            report["pilot"][name]=dict(choice=pick,test_s=test[pick],regret_pct=100*(test[pick]/min(test.values())-1))
    if target["steps"]==10:
        report["comparison"]="timing_only" if all(r["complete"] for r in group.values()) else "incomplete"
        return report
    base,chosen=group["sync"],group[target["choice"]]
    if not base["complete"] or not chosen["complete"]:
        return report
    delta=chosen["accuracy"]-base["accuracy"]
    report.update(comparison="paired",quality_delta_pp=100*delta,quality_pass=delta>=-.010000001,
                  selected_gpu_h=chosen["gpu_h"],sync_gpu_h=base["gpu_h"],
                  selected_saving_pct=100*(1-chosen["gpu_h"]/base["gpu_h"]),
                  total_control_gpu_h=sum(r["gpu_h"] for r in group.values() if r is not chosen))
    # A real pilot cannot cost less than its measured work. If the other candidates
    # ran well beyond step 5, charging their complete allocations is a conservative upper bound.
    if "pilot" in report and all(r["complete"] for r in group.values()):
        for trial in report["pilot"].values():
            other=[r for s,r in group.items() if s!=trial["choice"]]
            trial["cost_floor_gpu_h"]=group[trial["choice"]]["gpu_h"]+sum(
                sum(r["series"][i]["total_s"] for i in range(1,6))*target["gpus"]/3600 for r in other)
            trial["cost_ceiling_gpu_h"]=sum(r["gpu_h"] for r in group.values())
            if all(r.get("pilot_h") is not None for r in other):
                bill=group[trial["choice"]]["gpu_h"]+sum(r["pilot_h"] for r in other)
                trial["charged_gpu_h"]=bill
                trial["net_vs_sync_pct"]=100*(1-bill/base["gpu_h"])
            trial["quality_pass"]=group[trial["choice"]]["accuracy"]>=base["accuracy"]-.010000001
    return report


def collect(root,scratch):
    spec=(root/"protocol.json").read_bytes()
    if hashlib.sha256(spec).hexdigest()!=(root/"protocol.sha256").read_text().split()[0]:
        raise ValueError("Protocol digest mismatch")
    protocol=json.loads(spec)
    jobs={j:(mode,g,sch,n,None) for j,(mode,g,sch,n) in FIXED.items()}
    rawids=list(jobs)
    with (root/"registered-jobs.tsv").open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            mode,label=LABELS[row["type"]]
            rawids.append(row["jobid"])
            target=protocol["targets"][label]
            for idx,sch in enumerate(SCHED):
                jobs[row["jobid"]+"_"+str(idx)]=(mode,target["gpus"],sch,target["steps"],label)
    repeat=root/"repeat-8b.tsv"
    if repeat.is_file():
        name,parent,gpus,hours=repeat.read_text().strip().split("\t")
        assert name=="8b4-s2" and int(gpus)==4 and int(hours)==7
        rawids.append(parent)
        for idx,sch in enumerate(("tail","sync")):
            jobs[parent+"_"+str(idx)]=("holdout",4,sch,50,"8b-4gpu-s2")
    retryfile=root/"logs/replacements.tsv"
    replaced={}
    origin={j:j for j in jobs}
    if retryfile.exists():
        for line in retryfile.read_text().splitlines():
            if not line.strip():
                continue
            old,new=line.split("\t")
            if old not in jobs or new in jobs or old in replaced:
                raise ValueError("Invalid attempt lineage")
            jobs[new]=jobs[old]
            replaced[old]=new
            origin[new]=origin[old]
            rawids.append(new.split("_")[0])
    raw=subprocess.check_output(["sacct","-X","--array","-P","-j",",".join(rawids),
        "-o","JobID,JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End"],text=True)
    accounting={r["JobID"]:r for r in csv.DictReader(raw.splitlines(),delimiter="|")}
    records={}
    for jid,(mode,g,sch,n,label) in jobs.items():
        a=accounting.get(jid,{})
        state=a.get("State","UNKNOWN")
        elapsed=int(a.get("ElapsedRaw") or 0)
        mg=re.search(r"(?:^|,)gres/gpu=(\d+)",a.get("AllocTRES",""))
        if elapsed and (not mg or int(mg[1])!=g):
            raise ValueError("Check allocated GPUs for "+jid)
        series,acc,clock={},{},None
        pilot_h=None
        if elapsed and mode!="probe":
            directory=scratch/mode/a["JobIDRaw"]
            series,acc,clock=read_metrics(directory)
            if clock:
                start=float(clock[1]) if clock[1] else dt.datetime.fromisoformat(a["Start"]).timestamp()
                seconds=clock[0]-start
                if 0 < seconds <= elapsed+2:
                    pilot_h=seconds*g/3600
        complete=state=="COMPLETED" and (mode=="probe" or all(i in series for i in range(1,n+1)))
        if n>=50 and acc.get(n) is None:
            complete=False
        records[jid]=dict(mode=mode,target=label,schedule=sch,allocation=a,state=state,
                         first_job=origin[jid],replaced_by=replaced.get(jid),
                         gpu_h=elapsed*g/3600,pilot_h=pilot_h,complete=complete,n_steps=len(series),accuracy=acc.get(n),
                         early=window(series,3,10),series=series)
    # Preserve failures and sum costs, but score only the newest attempt per arm.
    latest={}
    for jid,r in records.items():
        if jid in replaced:
            continue
        costs=sum(x["gpu_h"] for x in records.values() if x["first_job"]==r["first_job"])
        latest[jid]=dict(r,gpu_h=costs)
        if r["pilot_h"] is not None:
            latest[jid]["pilot_h"]=r["pilot_h"]+costs-r["gpu_h"]
    comparisons={key:outcome({r["schedule"]:r for r in latest.values() if r["target"]==key},val)
                 for key,val in protocol["targets"].items()}
    if repeat.is_file():
        pair={r["schedule"]:r for r in latest.values() if r["target"]=="8b-4gpu-s2"}
        repeat_result=dict(comparison="incomplete",choice="tail",seed=2)
        if all(pair[k]["complete"] for k in ("tail","sync")):
            t,s=pair["tail"],pair["sync"]
            delta=t["accuracy"]-s["accuracy"]
            repeat_result.update(comparison="paired",quality_delta_pp=100*delta,
                                 quality_pass=delta>=-.010000001,
                                 selected_saving_pct=100*(1-t["gpu_h"]/s["gpu_h"]))
        comparisons["8b-4gpu-s2"]=repeat_result
    return dict(collected_utc=dt.datetime.now(dt.timezone.utc).isoformat(),jobs=records,
                total_gpu_h=sum(r["gpu_h"] for r in records.values()),comparisons=comparisons)


if __name__=="__main__":
    result=collect(Path.cwd(),Path(os.environ["SCRATCH"])/"scaling-transfer")
    print(json.dumps(result,indent=2,allow_nan=False))
