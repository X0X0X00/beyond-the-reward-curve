"""Build a prospective specification from historical scores alone, before new target timings."""
from pathlib import Path
import hashlib
import json

SCHEDULES = ["sync", "tail", "sorted"]


def freeze(data):
    out = {
        "workload": {"algorithm":"grpo", "prompts":128, "responses":8, "max_response":4096,
                     "task":"MATH", "seed":1, "vllm_tp":1, "actor":"FSDP2 offload, AdamW"},
        "protocol": {
            "candidate_order": SCHEDULES,
            "primary": "Use the fastest schedule on the nearest historical model, same workload.",
            "note": "len4k chosen after historical replay. Only 8B and the new layouts are prospective.",
            "proxy": "Scale source generation and training by dense forward MACs per GPU. Carry residual time unchanged. Hold generated and accepted token counts fixed.",
            "timing": "Steps 3-10, excluding checkpoint and rollout dump time. Report every step, no outlier exclusion.",
            "quality": "Greedy validation on 500 fixed MATH problems, 4096-token limit. At final step require >= Sync minus 0.01 accuracy. Descriptive single seed.",
            "budget": "Report actual allocated GPU hours for all attempts, startup, validation, failures and pilots. Compare frozen choice vs Sync; report validation cost for alternatives separately. No target measurements used to choose.",
            "calibration_replay": "Secondary only. Use steps 3-5 of each schedule. For each phase, multiply predictions by the pooled ratio of total measured to total predicted seconds across schedules. Choose minimum calibrated sum, score on 6-10. Compare direct median under identical pilot budget. Charge steps 1-5 on each schedule, including startup, for this policy.",
            "failure": "Missing final validation or unfinished run is a failure, not a cheap successful trial. No equivalence inference.",
        },
        "data_sha256": {}, "targets": {}
    }
    # Number of dense multiplies per token (attention projections, SwiGLU, output head).
    def proxy(h, i, layers, q, kv=8, dim=128, vocab=151936):
        return layers * (2*h*(q+kv)*dim + 3*h*i) + vocab*h
    w = {"1.7b":proxy(2048,6144,28,16),"4b":proxy(2560,9728,36,32),"8b":proxy(4096,12288,36,32)}
    for source, prev_gpus, size, gpus, steps in [
            ("4b",2,"8b",4,50), ("4b",2,"4b",4,10), ("4b",2,"4b",2,10),
            ("1.7b",1,"1.7b",2,100)]:
        fn = data/f"q3_scores_{source}.json"
        out["data_sha256"][fn.name] = hashlib.sha256(fn.read_bytes()).hexdigest()
        src = {r["scheduler"]:r for r in json.loads(fn.read_text())["per_config"]
               if r["algo"]=="grpo" and r["variant"]=="len4k"}
        assert sorted(src)==sorted(SCHEDULES)
        projected = {}
        scale = w[size] / w[source] * prev_gpus / gpus
        for sch in SCHEDULES:
            r = src[sch]
            g, t = r["gen_s_meas"], r["train_s_meas"]
            o = r["sec_per_step_meas"] - g - t
            projected[sch] = dict(gen_s=g*scale,train_s=t*scale,other_s=o,total_s=(g+t)*scale+o)
        out["targets"][f"{size}-{gpus}gpu"] = dict(steps=steps, source=source, gpus=gpus,
            choice=min(SCHEDULES,key=lambda s:src[s]["sec_per_step_meas"]),
            proxy_choice=min(SCHEDULES,key=lambda s:projected[s]["total_s"]), predictions=projected)
    return out


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    payload = json.dumps(freeze(root.parent/"paper/data"), indent=2, sort_keys=True)+"\n"
    with (root/"protocol.json").open("x") as dst:
        dst.write(payload)
    print(hashlib.sha256(payload.encode()).hexdigest())
