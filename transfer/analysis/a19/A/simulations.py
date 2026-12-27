"""Deterministic, synthetic-only tests. No manifest or measured inputs are read."""
from pathlib import Path
from unittest.mock import patch
import extract
import run
from math import exp, isclose, log, sqrt
from random import Random
import json

from estimates import (
    CELLS, LOWER, UPPER, M, SMALL_M, pooled, within, variance, sd_ratio, latin,
)
from extract import (
    TIMING, WINDOWS, avg, common_subset, signal, rollout, timing, trainings,
)
import paired as sk
import squares as rs
from reporting import analyze


def check(test, message):
    if not test:
        raise AssertionError(message)


def near(x,y):
    check(isclose(x,y,rel_tol=1e-11,abs_tol=1e-11),f"simulated mismatch {x}, {y}")


def synthetic():
    rows,data = [],{}
    rng = Random(5591)
    perm = list(range(6,24))
    Random(85).shuffle(perm)
    for s in range(4,24):
        w = 0 if s<6 else perm.index(s)//2+1
        src = "old" if w==0 else "archive" if w<4 else "new"
        hw = ["4090 24GB","A6000","4090 48GB","A100 80GB","mixed"][s%5]
        for arm in "SK":
            rows.append(dict(id=f"{arm}{s}",design="SK",source=src,arm=arm,seed=s,
                             wave=w,slot=0,square=0,hardware=hw,valid=True,c_valid=True,
                             oom=False,a2=False))
    for q in (1,2):
        for w in range(4):
            for slot in range(4):
                cell = ((slot+w) if q==1 else (slot-w))%4
                a,s = ("R2","R3","S3","S2")[cell]
                if q==2:
                    a,s = ("S3","S2","R3","R2")[cell]
                wave = w+1+4*(q-1)
                rows.append(dict(id=f"w{wave}g{slot}",design="RS",source="new",arm=a,seed=int(s),
                                 wave=wave,slot=slot,square=q,hardware="4090 24GB",
                                 valid=True,c_valid=False,oom=False,a2=(wave,slot)==(6,3)))
    for r in rows:
        yy = 6+0.1*rng.random() + .3*(r["arm"]=="R")
        late = yy + rng.random()/100
        t = {f"{a}-{b}": 6+rng.random() for a,b in TIMING}
        tr = {f"{a}-{b}":dict(share=rng.random(),logmean=yy+.01)
              for a,b in (*WINDOWS,(41,50))}
        data[r["id"]] = dict(y=yy,L50=exp(yy),late=late,C=-50,E=.05 if r["arm"]=="R" else .15,
                             train=tr,uncap=yy-.2,gclip={50:.1},
                             natural={i:i+1 for i in range(53)},time=t,time_missing={})
    return rows,data


def boundaries():
    ok = sk.classify((LOWER,UPPER),(-.1,.1),True)
    check(ok==dict(label="相等",equiv=True,zero=True),"closed margin")
    check(sk.classify((LOWER,UPPER),(-.08,.08),False)["label"]=="未定","early veto")
    check(sk.classify((.01,.02),(.005,.03),False)["label"]=="小但能测出","small")
    check(sk.classify((.05,.06),(UPPER,.08),False)["label"]=="未定","95 boundary")
    for bounds in ((-.08,-.06),(.06,.08)):
        check(sk.classify(bounds,bounds,False)["label"]=="实质","material")
    check(sk.assessed([1],True)["label"] is None,"no df")
    check(rs.relation(dict(lo=0,hi=1),0)==0,"zero on boundary")
    for h in rs.HISTORY.values():
        check(rs.relation(dict(lo=h,hi=h),h)==0,"numeric compatibility")
        check(rs.relation(dict(lo=0,hi=h-1e-12),h)==-1,"below")
        check(rs.relation(dict(lo=h+1e-12,hi=1),h)==1,"above")
    a = sk.early({1:(-1,-2),2:(-3,-2)},False)
    check(a[1:3]==(1.,False),"mean C ratio")
    bad = sk.early({1:(1,-1),2:(-1,-1)},False)
    check(bad[1] is None and bad[2] is None,"C zero")
    check(sk.early({1:(1,-1),2:(1,-1)},False)[2] is True,"interval still shifts")
    check(sk.early({1:(.1,0),2:(.15,.12)},True)[2] is None,"zero E")
    point = sk.early({1:(.2,.1),2:(.05,.1)},True)
    near(point[1],1.)
    check(sk.early({1:(.12,.1),2:(.12,.1)},True)[2] is True,"early change")
    for edge in (.95,1.05):
        sample = sk.early({1:(edge,1.),2:(edge,1.)},True)
        check(sample[3]["magnitude_shift"] is False,"early equality")


def grouping():
    c,b,zero = signal([1]*4+[4064]*4,[-1]*4+[1]*4)
    near(c,4063/(2*(sqrt(8/7)+1e-6)))
    near(b,c)
    check(zero==0 and signal([2]*8,[3]*8)==(0.,0.,1),"zero-variance rule")
    def fake(texts,**kw):
        check(not kw["add_special_tokens"] and not kw["truncation"],"tokenizer options")
        return {"input_ids":[range(int(s)) for s in texts]}
    records = [dict(uid=i,score=1 if j>3 else -1,output=str(4064 if j>3 else 1))
               for j in range(8) for i in range(128)]
    Random(19).shuffle(records)
    result = rollout(records,fake)
    near(result["C"],c)
    near(result["B"],b)
    near(result["retrunc"],.5)
    check(common_subset([{"natural":{i:i+1 for i in range(50)}}]*2)[1][0]==log(25.5),
          "50 is enough")
    check(common_subset([{"natural":{i:i+1 for i in range(49)}}]*2)[1]==[None,None],
          "49 is too few")
    m = {u:{"timing_s/step":8.,"dapo/clipped_responses_accepted":u,
            "response_length/mean":u} for u in range(1,51)}
    m[7]["timing_s/step"]=800.
    m[50]["timing_s/save_checkpoint"]=4.
    near(timing(m,50)[0]["3-10"],107.)
    near(timing(m,50)[0]["21-50"],8.-4/30)
    check(timing(m,10)[0]["3-10"] is None,"missing checkpoint")
    m[50]["timing_s/save_checkpoint"]=8.
    check(timing(m,50)[0]["41-50"] is None,"nonpositive time")
    m[20].pop("timing_s/step")
    check(timing(m,50)[0]["11-20"] is None,"missing step")
    tr = trainings(m,1,2)
    near(tr["share"],3/2048)
    near(tr["logmean"],log(2)/2)


def extraction_phases():
    """Mock files to verify tokenization, stage-specific access and missing C."""
    readings = []
    def synthetic_rows(path):
        readings.append((path.parent.name,path.name))
        if path.parent.name=="val_generations":
            return [dict(input=str(i),output="4064" if i<10 else "5") for i in range(500)]
        if path.parent.name=="rollouts":
            return [dict(uid=i,score=0,output="8") for i in range(128) for j in range(8)]
        return [dict(step=u,data={"dapo/clipped_responses_accepted":100,
                                  "response_length/mean":4,"timing_s/step":11,
                                  "timing_s/save_checkpoint":int(u==50)})
                for u in range(1,51)]
    def tokenizer(texts,**kw):
        return {"input_ids":[range(int(x)) for x in texts]}
    row = dict(path="synthetic",design="SK",c_valid=True)
    with patch.object(extract,"lines",side_effect=synthetic_rows), \
         patch.object(run,"lines",side_effect=synthetic_rows), \
         patch.object(Path,"glob",return_value=[Path("metrics.test.jsonl")]):
        x = run.extract_phase(row,"primary",tokenizer)
        check(x["C"]==0 and x["E"]==100/1024 and len(readings)==12,"principal extraction")
        near(x["L50"],(10*4064+490*5)/500)
        readings.clear()
        x = run.extract_phase(dict(row,c_valid=False),"primary",tokenizer)
        check(x["C"] is None and len(readings)==2,"missing C")
        readings.clear()
        x = run.extract_phase(row,"secondary",tokenizer)
        check(len(x["natural"])==490 and x["gclip"][50]==.02 and len(readings)==4,
              "secondary extraction")
        near(x["uncap"],log(5))
        readings.clear()
        x = run.extract_phase(row,"timing",None)
        check(len(readings)==1,"timing access")
        near(x["time"]["41-50"],10.9)
        readings.clear()
        x = run.extract_phase(row,"history",tokenizer)
        check(len(readings)==56 and len(x["roll"])==50 and x["gclip"][10]==.02,
              "historical extraction")
        json.dumps(x,allow_nan=False)


def square_cases():
    data = {k:[1.,2.,3.,4.] for k in CELLS}
    near(pooled(data,seeds=(2,),unequal=True)[2],12)
    near(pooled(data,unequal=True)[2],24)
    near(pooled(data)[1],sqrt(5/3/8))
    near(pooled(data,seeds=(2,))[1],sqrt(5/3)/2)
    check(pooled(data,squares=(2,))[2]==12,"square df")
    for k in CELLS:
        data[k] = [x+(k[0]+k[1])*(k[2]=="R") for x in data[k]]
    data[1,2,"R"].pop()
    data[1,3,"S"] = data[1,3,"S"][:2]
    check(pooled(data)[2]==21,"unequal sizes")
    near(pooled(data)[0],4+.5/4)
    v = ((2+5*6)/21)*(1/3+1/2+6/4)/16
    # Three observations contribute SS 2, two observations contribute SS 0.5.
    near(pooled(data)[1]**2,v+.5/21*(1/3+1/2+6/4)/16)
    check(len(rs.endpoint_cases(data,rs.reading(rs.estimates(data,{})))["scenarios"])==6,
          "Cartesian endpoint scenarios")
    data[1,2,"R"] = []
    check(pooled(data)[0] is None and pooled(data,seeds=(3,))[0] is not None,"empty cell")
    check(rs.endpoint_cases(data,{})["scenarios"]==[],"empty scenario")
    check(sd_ratio((1.,12),(0.,12))==(None,None),"zero S sd")
    check(pooled({k:[1.]*4 for k in CELLS},unequal=True)[2] is None,"zero Welch denominator")
    check(pooled({k:[1.] for k in CELLS})[1] is None,"no residual df")
    check(latin([],[])[0]["all"][0] is None,"nonestimability")
    return dict(welch_seed=12,welch_all=24,unequal_df=21)


def integrated():
    rows,data = synthetic()
    out,notes = analyze(rows,data,"primary")
    check(out["sk"]["20"]["n"]==20 and out["sk"]["18"]["n"]==18,"both SK sets")
    check(notes["sk"]["wave_n"]==dict.fromkeys(range(1,10),2),"original batches")
    check(out["sk"]["A"]["serial"]["lo"] is None,"two-pair stratum")
    check(out["rs"]["main"]["all"]["df"]==24,"full residual df")
    check(out["rs_no_a2"]["main"]["all"]["df"]==23,"drop a2")
    check(out["rs_no_a2"]["sd"]["dfR"]==11 and out["rs_no_a2"]["sd"]["dfS"]==12,
          "variance ratio df")
    for q in ("q1","q2"):
        check(out["rs"]["latin"][q]["all"]["df"]==6 and notes["rs"]["latin"][q]["rank"]==10,
              "square rank")
        near(out["rs"]["main"][q]["mean"],out["rs"]["latin"][q]["all"]["mean"])
    check(out["rs_no_a2"]["latin"]["q2"]["all"]["df"]==5,"a2 df")
    for r in rows:
        if r["design"]=="RS":
            data[r["id"]]["E"] = .35 if r["arm"]=="R" else 1.
    test = rs.early_rs([r for r in rows if r["design"]=="RS"],data,{})
    check(all(not x["flag"] for x in test.values()),"threshold 0.35")
    for r in rows:
        if r["design"]=="RS":
            data[r["id"]]["E"] = .36 if r["arm"]=="R" else int(r["seed"]==2)
    test = rs.early_rs([r for r in rows if r["design"]=="RS"],data,{})
    check(test["q1s2"]["flag"] and test["q2s3"]["ratio"] is None and not test["q2s3"]["flag"],
          "zero S truncation")
    data["K6"]["C"]=None
    check(analyze(rows,data,"primary")[0]["sk"]["18"]["signal_shift"] is None,"missing C")
    for r in rows:
        if r["id"] in ("K10","S15","K20","w6g3"):
            r.update(valid=False,oom=True)
            del data[r["id"]]
    out,notes = analyze(rows,data,"primary")
    check(len(notes["sk"]["18"]["endpoints"])==4 and notes["sk"]["18"]["oom_selection_warning"],
          "OOM SK endpoints")
    check(notes["sk"]["20"]["oom_assignment"]=={10:M,15:-M,20:M},"directional missing")
    check(len(notes["rs"]["bounded"]["scenarios"])==2,"one missing run")
    near(notes["rs"]["bounded"]["scenarios"][0]["main"]["all"]["mean"],
         out["rs"]["main"]["all"]["mean"]-SMALL_M/16)
    sec,nums = analyze(rows,data,"secondary")
    check(sec["intersection"]["rs"]["s2"]["mean"] is None,"suppress aggregate intersection")
    check(sec["intersection"]["rs"]["q1s2"] is not None,"retain estimable groups")
    check(nums["intersection_sizes"]["sk"][4]["n"]==53,"intersection n")
    timed,tn = analyze(rows,data,"timing")
    check(timed["3_10"]["rs"]["sdS"]>0,"pooled S timing sd")
    json.dumps([out,notes,sec,nums,timed,tn],allow_nan=False)
    return dict(rank=10,full_df=24,drop_df=23,latin_df=6,drop_latin_df=5)


def run_tests():
    boundaries()
    grouping()
    extraction_phases()
    return dict(boundaries=True,grouping=True,extraction_phases=True,
                squares=square_cases(),integrated=integrated(),passed=True)
