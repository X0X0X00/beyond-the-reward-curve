"""Extract replay workloads from finished GRPO runs (runs on the host that holds the runs, CPU only).

    python extract_workload.py --run <run dir .../GRPO/<name>> --train <train.parquet> --tokenizer <model dir>
                               --cap <response limit> --steps 1-10 --out <workload.json>

Output is numbers only: train.parquet row positions, response token lengths, round structure and the
measured step timings. No prompt or response text leaves the host.

Sync runs have no per-request ledger. Their lengths come from re-tokenizing the dumped responses
(rollouts/<step>.jsonl, special tokens stripped) and adding one token for the end-of-sequence marker, then
calibrating each step against token_accounting.jsonl: the k longest responses become clipped at the cap,
where k is the logged clipped count, and the remaining residual is spread over the unclipped responses in
proportion to their length. The calibration error before and after is recorded.

Tail and Sorted runs use sched_ledger.jsonl: exact token counts for finished requests, partial counts for
aborted ones, the round structure (kind, prompts, responses per prompt) and the request outcomes.
"""
import argparse, collections, glob, json, os

import pyarrow.parquet as pq


def owning_metrics(run):
    """step -> (attempt, metrics) for the last attempt that logged the step."""
    out = {}
    for path in sorted(glob.glob(os.path.join(run, "metrics.*.jsonl"))):
        att = os.path.basename(path)[len("metrics."):-len(".jsonl")]
        for line in open(path):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            step, data = rec.get("step"), rec.get("data", rec)
            if step is None or "timing_s/step" not in data:
                continue
            if step not in out or att >= out[step][0]:
                out[step] = (att, data)
    return out


def token_accounting(run):
    """step -> list of round records from the owning attempt (last one written for the step)."""
    out = {}
    path = os.path.join(run, "token_accounting.jsonl")
    if not os.path.exists(path):
        return out
    for line in open(path):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if "step" in rec:
            out[rec["step"]] = rec
    return out


def data_seed(run):
    """data.seed of the run (the Tail/Sorted trainers seed the round permutation with it)."""
    for path in sorted(glob.glob(os.path.join(run, "meta", "args.*.txt"))):
        seed = None
        for line in open(path):
            if line.startswith("data.seed="):
                seed = int(line.strip().split("=", 1)[1])  # the last occurrence wins, like Hydra overrides
        if seed is not None:
            return seed
    return None


def measured(m):
    keep = ("timing_s/gen", "timing_s/reward", "timing_s/step", "timing_s/gen_round_max", "timing_s/gen_round_min",
            "timing_s/sched_time_to_stop", "timing_s/sched_drain_after_stop",
            "timing_s/agent_loop/generate_sequences/max", "timing_s/agent_loop/generate_sequences/mean",
            "tokens/attempted_response", "tokens/accepted_response", "tokens/attempted_prompt")
    return {k: m[k] for k in keep if k in m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--cap", type=int, required=True)
    ap.add_argument("--steps", default="1-10")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = map(int, a.steps.split("-"))
    steps = list(range(lo, hi + 1))

    table = pq.read_table(a.train).to_pylist()
    index_to_row = {r["extra_info"]["index"]: pos for pos, r in enumerate(table)}
    name = os.path.basename(os.path.normpath(a.run))
    sched = name.split("-")[2]
    mets = owning_metrics(a.run)
    out = dict(run=name, schedule=sched, cap=a.cap, steps={}, notes=[], data_seed=data_seed(a.run))

    if sched == "sync":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        # decoded prompt text -> train row, built exactly like the dump (chat template, decode without specials)
        key_to_row = {}
        for pos, r in enumerate(table):
            ids = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=True)
            if isinstance(ids, dict):
                ids = ids["input_ids"]
            key_to_row[tok.decode(ids, skip_special_tokens=True)] = pos
        acct = token_accounting(a.run)
        for s in steps:
            path = os.path.join(a.run, "rollouts", f"{s}.jsonl")
            if not os.path.exists(path) or s not in mets:
                continue
            groups = collections.OrderedDict()
            for line in open(path):
                x = json.loads(line)
                groups.setdefault(x["uid"], []).append(x)
            prompts, lens = [], []
            unmatched = 0
            for uid, rows in groups.items():
                row = key_to_row.get(rows[0]["input"])
                if row is None:
                    unmatched += 1
                    continue
                prompts.append(row)
                lens.append([min(a.cap, len(tok(x["output"], add_special_tokens=False)["input_ids"]) + 1) for x in rows])
            flat = [l for g in lens for l in g]
            m = mets[s][1]
            true_total = int(m["tokens/accepted_response"])
            rounds = (acct.get(s) or {}).get("rounds") or []
            clipped_true = int(sum(r.get("clipped", 0) for r in rounds)) if rounds else None
            raw_total = sum(flat)
            # calibrate: k longest -> cap, then spread the residual over the rest in proportion to length
            order = sorted(range(len(flat)), key=lambda i: -flat[i])
            k = clipped_true if clipped_true is not None else sum(1 for l in flat if l >= a.cap)
            cal = list(flat)
            for i in order[:k]:
                cal[i] = a.cap
            rest = [i for i in range(len(cal)) if cal[i] < a.cap]
            resid = true_total - sum(cal)
            base = sum(cal[i] for i in rest) or 1
            acc = 0.0
            for i in rest:
                acc += resid * cal[i] / base
                d = int(round(acc))
                acc -= d
                cal[i] = max(1, min(a.cap - 1, cal[i] + d))
            n = len(groups[next(iter(groups))]) if groups else 0
            it = iter(cal)
            cal_lens = [[next(it) for _ in g] for g in lens]
            out["steps"][s] = dict(
                attempt=mets[s][0], prompts=prompts, lengths=cal_lens, n=n,
                unmatched_prompts=unmatched, raw_total=raw_total, calibrated_total=sum(cal),
                true_total=true_total, clipped_true=clipped_true, clipped_raw=sum(1 for l in flat if l >= a.cap),
                measured=measured(m))
    else:
        ledger = collections.defaultdict(list)
        for line in open(os.path.join(a.run, "sched_ledger.jsonl")):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            ledger[(r["step"], r["attempt"])].append(r)
        for s in steps:
            if s not in mets:
                continue
            att, m = mets[s]
            rr = sorted(ledger.get((s, att), []), key=lambda r: r["round"])
            if not rr:
                out["notes"].append(f"step {s}: no ledger rounds for attempt {att}")
                continue
            rounds = []
            for r in rr:
                R = r["n_launch"]
                aborted = set(r.get("req_aborted") or [])
                rounds.append(dict(
                    round=r["round"], kind=r["kind"], n_launch=R,
                    prompts=[index_to_row[p["index"]] for p in r["prompts"]],
                    prompt_outcome=[p["outcome"] for p in r["prompts"]],
                    req_tokens=r["req_tokens"], req_outcome=r["req_outcome"],
                    req_finished=[0 if i in aborted else 1 for i in range(len(r["req_tokens"]))],
                    req_submit_s=r["req_submit_s"], req_return_s=r["req_return_s"],
                    req_gen_end_s=r.get("req_gen_end_s"), req_seq=r.get("req_seq"),
                    submitted_s=r["submitted_s"], stop_s=r["stop_s"], end_s=r["end_s"]))
            out["steps"][s] = dict(attempt=att, rounds=rounds, measured=measured(m))
    json.dump(out, open(a.out, "w"))
    print(json.dumps(dict(run=name, schedule=sched, steps=sorted(out["steps"]), notes=out["notes"],
                          calibration=[(s, v.get("raw_total"), v.get("calibrated_total"), v.get("true_total"),
                                        v.get("clipped_raw"), v.get("clipped_true"), v.get("unmatched_prompts"))
                                       for s, v in sorted(out["steps"].items()) if "raw_total" in v])))


if __name__ == "__main__":
    main()
