# Copyright 2026 the authors of "Beyond the Reward Curve"
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Per-step accounting for the Tail and Sorted schedulers (sync runs use recipe/dapo/token_accounting.py).

Same metric names as StepTokenStats where the meaning carries over, so scripts/summarize_runs.py reads these runs
unchanged; one generation "round" here plays the role of a sync gen batch.

  dapo/gen_rounds            rounds this step (Tail: short/long rounds incl. DAPO top-ups; Sorted: usually 1-2).
                             NOT comparable across schedulers: a Sorted round can complete up to 4P groups.
  dapo/gen_batch_equiv       gen_prompts / P = the work in units of sync gen batches (sync: equals gen_rounds);
                             use this, not gen_rounds, when comparing schedulers (the cap is cap * P complete groups)
  dapo/gen_prompts           complete groups (prompts whose n responses all finished in their round); in sync every
                             generated prompt is a complete group, so the meaning is the same. Prompts launched
                             (incl. unfinished ones) are sched/launched_prompts
  dapo/gen_responses         requests launched (Tail short rounds launch floor(1.25 n) per prompt)
  dapo/valid_groups          complete groups whose acc varies (or n == 1), for every algorithm, exactly as sync
                             (token_accounting.record_no_filter / record_filter): for DAPO these are the kept groups,
                             for GRPO/PPO (no filter, everything complete is trained on) the groups with a non-zero
                             advantage. sched/kept_groups counts what the filter actually kept (GRPO/PPO: all)
  dapo/acceptance_rate       valid_groups / gen_prompts
  tokens/attempted_prompt    prompt tokens of every request returned (Tail: n_launch copies per prompt; requests
                             aborted before admission included), cf. sync: n copies per generated prompt
  tokens/attempted_prompt_unique  prompt tokens once per prompt launch (a deferred prompt counts again when it is
                             relaunched), as sync's attempted_prompt_unique (once per generated prompt)
  dapo/clipped_responses_filtered  responses of filtered groups that hit the length limit (as sync)
  tokens/attempted_response  every response token decoded this step, finished or aborted
     = accepted + filtered + surplus + extra + unfinished          (tokens/accounting_gap checks it)
  tokens/extra_response      Tail: responses beyond the first n of a complete prompt (speculation, aborted or late)
  tokens/unfinished_response responses of prompts not complete when their round stopped (deferred, regenerated later)
  tokens/aborted_response    subset of extra + unfinished that came back aborted mid-generation (the rest had finished)
  tokens/deferred_then_filtered_response  filtered groups whose prompt had been deferred before (this launch's tokens;
                             the earlier launches are in the ledger)
  sched/*                    launched / regenerated / deferred prompts, queue or buffer length, long round flag, round
                             wall times (submit, time to stop condition, drain after abort)

DAPO_TOKEN_LOG gets the same per-step JSON line as sync (status ok | cap_hit). SCHED_LEDGER (if set) gets one line
per round with every request's outcome, tokens and submit/return time and every prompt's key, dataset index and how
often it had been deferred: enough to recompute tail overhead across steps offline.
"""

import json
import os
import time
from collections import defaultdict

import numpy as np

from .policies import EXTRA, FILTERED, KEPT, UNFINISHED, std_filter


def _informative(vals) -> bool:
    """Sync's definition of a valid group: the filter metric varies (or n == 1); unknown values count as valid,
    as in sync when the metric is missing."""
    if any(v is None for v in vals):
        return True
    return std_filter([float(v) for v in vals])


def _zero_var_split(groups, values):
    """Count zero-variance groups that are all correct / all wrong (by mean of the filter metric)."""
    allc = allw = 0
    for _, grp in groups:
        v = [values[r] for r in grp]
        if len(v) > 1 and float(np.std(v)) == 0:
            m = float(np.mean(v))
            allc += m >= 1.0 - 1e-6
            allw += m <= 1e-6
    return allc, allw


class SchedStepStats:
    def __init__(self, n_per_prompt: int, max_response_length: int, mode: str, prompts_per_step: int = 0):
        self.n, self.max_len, self.mode = n_per_prompt, max_response_length, mode
        self.P = prompts_per_step
        self.log_path = os.environ.get("DAPO_TOKEN_LOG")
        self.ledger_path = os.environ.get("SCHED_LEDGER")
        self.attempt = os.environ.get("DAPO_ATTEMPT")
        self.reset()

    def reset(self):
        self.c = defaultdict(float)
        self.rounds = []

    def record_round(self, step: int, rr, prompt_tokens: dict, timing: dict, queue_after=None):
        """rr: finished RoundResult (policies.py); prompt_tokens: request -> prompt length. queue_after is set later
        by set_queue_after (after the policy has removed this round's completed prompts)."""
        spec, n = rr.spec, self.n
        tok = rr.tokens_by_outcome()
        tokens = rr.tokens
        aborted_tok = sum(tokens[r] for r in rr.came_back_aborted)
        clipped = sum(1 for r, t in tokens.items() if t >= self.max_len and r not in rr.came_back_aborted)
        regenerated = sum(1 for it in spec.prompts if it.defers > 0)
        dtf = [(p, g) for p, g in rr.filtered if spec.prompts[p].defers > 0]
        R = spec.n_launch
        prompt_unique = sum(max(prompt_tokens.get(r, 0) for r in range(p * R, (p + 1) * R)) for p in range(len(spec.prompts)))
        valid = sum(1 for _, g in rr.kept + rr.filtered if _informative([rr.values.get(r) for r in g]))
        clipped_filtered = sum(1 for _, g in rr.filtered for r in g if tokens[r] >= self.max_len)
        c = self.c
        c["gen_rounds"] += 1
        c["long_rounds"] += spec.kind == "long"
        c["gen_prompts"] += rr.n_complete
        c["gen_responses"] += len(tokens)
        c["launched_prompts"] += len(spec.prompts)
        c["regenerated_prompts"] += regenerated
        c["deferred_prompts"] += len(rr.unfinished)
        c["valid_groups"] += valid
        c["kept_groups"] += len(rr.kept)
        c["filtered_groups"] += len(rr.filtered)
        c["aborted_requests"] += len(rr.came_back_aborted)
        c["attempted_response"] += sum(tokens.values())
        c["attempted_prompt"] += float(sum(prompt_tokens.values()))
        c["attempted_prompt_unique"] += float(prompt_unique)
        c["clipped_filtered"] += clipped_filtered
        c["kept_response"] += tok[KEPT]
        c["filtered_response"] += tok[FILTERED]
        c["extra_response"] += tok[EXTRA]
        c["unfinished_response"] += tok[UNFINISHED]
        c["aborted_response"] += aborted_tok
        c["clipped_attempted"] += clipped
        c["deferred_then_filtered_groups"] += len(dtf)
        c["deferred_then_filtered_response"] += sum(tokens[r] for _, g in dtf for r in g)
        allc, allw = _zero_var_split(rr.kept + rr.filtered, rr.values)
        c["all_correct_groups"] += allc
        c["all_wrong_groups"] += allw
        kept_len = [tokens[r] for _, g in rr.kept for r in g]
        rnd = {
            "kind": spec.kind,
            "prompts": len(spec.prompts),
            "n_launch": spec.n_launch,
            "requests": len(tokens),
            "complete": rr.n_complete,
            "kept": len(rr.kept),
            "valid": valid,
            "filtered": len(rr.filtered),
            "unfinished": len(rr.unfinished),
            "regenerated": regenerated,
            "aborted_requests": len(rr.came_back_aborted),
            "tokens": {k: int(v) for k, v in tok.items()},
            "aborted_tokens": int(aborted_tok),
            "kept_resp_len_mean": float(np.mean(kept_len)) if kept_len else 0.0,
            "queue_after": queue_after,
            "submitted_s": round(timing.get("submitted_s") or 0.0, 3),
            "stop_s": round(timing["stop_s"], 3) if timing.get("stop_s") is not None else None,
            "end_s": round(timing.get("end_s") or 0.0, 3),
        }
        self.rounds.append(rnd)
        if self.ledger_path:
            rel_ret = timing.get("t_return")
            rel_sub = timing.get("t_submit")
            rec = {
                "step": step,
                "round": len(self.rounds),
                "attempt": self.attempt,
                "time": time.time(),
                **{k: rnd[k] for k in ("kind", "n_launch", "submitted_s", "stop_s", "end_s")},
                "prompts": [
                    {"key": it.key, "index": it.index, "defers": it.defers, "first_step": it.first_step,
                     "outcome": "kept" if p in dict(rr.kept) else "filtered" if p in dict(rr.filtered) else "unfinished"}
                    for p, it in enumerate(spec.prompts)
                ],
                "req_tokens": [int(tokens[r]) for r in range(len(tokens))],
                "req_outcome": [rr.outcome[r] for r in range(len(tokens))],
                "req_aborted": sorted(int(r) for r in rr.came_back_aborted),
                "req_submit_s": [round(float(x), 3) for x in rel_sub] if rel_sub is not None else None,
                "req_return_s": [round(float(x), 3) for x in rel_ret] if rel_ret is not None else None,
                # order in which results were handed to the tracker (= arrival order at the driver)
                # and when generation ended in the agent loop worker (s after the round's t0; null if unknown)
                "req_seq": [int(x) for x in timing["seq"]] if timing.get("seq") is not None else None,
                "req_gen_end_s": [round(float(x), 3) if np.isfinite(x) else None for x in timing["t_gen_end"]]
                if timing.get("t_gen_end") is not None else None,
            }
            os.makedirs(os.path.dirname(os.path.abspath(self.ledger_path)), exist_ok=True)
            with open(self.ledger_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rnd

    def set_queue_after(self, queue_len: int):
        """Pending prompts after the policy processed the last round (collect_step's after_round hook)."""
        if self.rounds:
            self.rounds[-1]["queue_after"] = int(queue_len)

    def finalize(self, batch, surplus_tokens: float, surplus_groups: int, step: int, queue_len: int):
        resp_len = batch.batch["responses"].shape[-1]
        resp = batch.batch["attention_mask"][:, -resp_len:].sum(-1)
        prompt = batch.batch["attention_mask"][:, :-resp_len].sum(-1)
        c = self.c
        c["accepted_response"] = float(resp.sum())
        c["accepted_prompt"] = float(prompt.sum())
        c["clipped_accepted"] = float((resp >= self.max_len).sum())
        c["surplus_response"] = float(surplus_tokens)
        c["surplus_groups"] = float(surplus_groups)
        gap = c["attempted_response"] - (
            c["accepted_response"] + c["surplus_response"] + c["filtered_response"] + c["extra_response"]
            + c["unfinished_response"]
        )
        ends = [r["end_s"] for r in self.rounds] or [0.0]
        stops = [r["stop_s"] for r in self.rounds if r["stop_s"] is not None]
        drains = [r["end_s"] - r["stop_s"] for r in self.rounds if r["stop_s"] is not None]
        metrics = {
            "dapo/gen_rounds": c["gen_rounds"],
            "dapo/gen_batch_equiv": c["gen_prompts"] / self.P if self.P else float("nan"),
            "dapo/gen_prompts": c["gen_prompts"],
            "dapo/gen_responses": c["gen_responses"],
            "dapo/valid_groups": c["valid_groups"],
            "dapo/all_correct_groups": c["all_correct_groups"],
            "dapo/all_wrong_groups": c["all_wrong_groups"],
            "dapo/surplus_groups": c["surplus_groups"],
            "dapo/acceptance_rate": c["valid_groups"] / max(c["gen_prompts"], 1),
            "tokens/attempted_response": c["attempted_response"],
            "tokens/accepted_response": c["accepted_response"],
            "tokens/filtered_response": c["filtered_response"],
            "tokens/surplus_response": c["surplus_response"],
            "tokens/extra_response": c["extra_response"],
            "tokens/unfinished_response": c["unfinished_response"],
            "tokens/aborted_response": c["aborted_response"],
            "tokens/deferred_then_filtered_response": c["deferred_then_filtered_response"],
            "tokens/accounting_gap": gap,
            "tokens/attempted_prompt": c["attempted_prompt"],
            "tokens/attempted_prompt_unique": c["attempted_prompt_unique"],
            "tokens/accepted_prompt": c["accepted_prompt"],
            "dapo/clipped_responses_attempted": c["clipped_attempted"],
            "dapo/clipped_responses_filtered": c["clipped_filtered"],
            "dapo/clipped_responses_accepted": c["clipped_accepted"],
            "sched/kept_groups": c["kept_groups"],
            "sched/long_rounds": c["long_rounds"],
            "sched/launched_prompts": c["launched_prompts"],
            "sched/regenerated_prompts": c["regenerated_prompts"],
            "sched/deferred_prompts": c["deferred_prompts"],
            "sched/filtered_groups": c["filtered_groups"],
            "sched/deferred_then_filtered_groups": c["deferred_then_filtered_groups"],
            "sched/aborted_requests": c["aborted_requests"],
            "sched/pending_prompts": float(queue_len),
            "timing_s/gen_round_max": max(ends),
            "timing_s/gen_round_min": min(ends),
            "timing_s/sched_time_to_stop": float(np.sum(stops)) if stops else 0.0,
            "timing_s/sched_drain_after_stop": float(np.sum(drains)) if drains else 0.0,
        }
        self.dump(step, "ok", metrics)
        return metrics

    def dump(self, step, status, metrics=None):
        if not self.log_path:
            return
        rec = {"step": step, "status": status, "attempt": self.attempt, "time": time.time(), "scheduler": self.mode,
               "rounds": self.rounds, "counters": dict(self.c)}
        if metrics is not None:
            rec["metrics"] = metrics
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
