"""Retrospective target-calibration sensitivity. Only default seeds enter calibration."""
import json
from statistics import mean
from replay import DATA, ROOT, SIZES, SCHEDULES, write_csv


def phases(r, suffix):
    g,t = r["gen_s_"+suffix],r["train_s_"+suffix]
    return g,t,r["sec_per_step_"+suffix]-g-t


def simulate(z):
    scores=json.loads((DATA/f"q3_scores_{z}.json").read_text())["per_config"]
    pilot_runs = [r for r in json.loads((DATA/"live_progress.json").read_text())["completed_larger_runs"]
                  if r["model"]==z and r["variant"]=="s1"]
    forecasts = {(r["algo"],r["scheduler"]):r for r in scores if r["variant"]=="default"}
    tests = [r for r in scores if r["variant"]!="default"]
    assert len(pilot_runs)==9 and len(tests)==54
    for count in (0,1,3,9):
        pilots = [r for r in pilot_runs if count==9 or
                  (r["scheduler"]=="sync" and (count==3 or (count==1 and r["algorithm"]=="grpo")))]
        assert len(pilots)==count
        for mode in (["frozen"] if not count else ["scalar","phases"]):
            if count:
                pred = [phases(forecasts[r["algorithm"],r["scheduler"]],"pred") for r in pilots]
                obs = [(r["gen_s"],r["train_s"],r["sec_per_step"]-r["gen_s"]-r["train_s"]) for r in pilots]
                if mode=="scalar":
                    gains=[sum(map(sum,obs))/sum(map(sum,pred))]*3
                else:
                    gains=[sum(a)/sum(b) for a,b in zip(zip(*obs),zip(*pred))]
            else:
                gains=[1]*3
            scores_by_task={}
            errors=[]
            for r in tests:
                f=sum(x*y for x,y in zip(phases(r,"pred"),gains))
                t=r["sec_per_step_meas"]
                errors.append(100*(f/t-1))
                scores_by_task.setdefault((r["algo"],r["variant"]),{})[r["scheduler"]]=(f,t)
            regret=[]
            for g in scores_by_task.values():
                assert set(g)==set(SCHEDULES)
                pick=min(SCHEDULES,key=lambda s:g[s][0])
                regret.append(100*(g[pick][1]/min(t for f,t in g.values())-1))
            yield dict(size=z,default_runs=count,method=mode,heldout_configs=len(errors),
                       mape=mean(map(abs,errors)),under_by_gt10=sum(x< -10 for x in errors),
                       worst_under_pct=max(0,-min(errors)),hits=sum(x==0 for x in regret),
                       mean_regret_pct=mean(regret),archival_full_gpu_h=sum(r["gpu_h_total"] for r in pilots),
                       generation_gain=gains[0],train_gain=gains[1],other_gain=gains[2])


if __name__=="__main__":
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    write_csv(out/"calibration.csv",[row for z in SIZES for row in simulate(z)])
