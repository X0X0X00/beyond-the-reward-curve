# Copyright 2026 the authors of "Beyond the Reward Curve"
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Per-step generation/token accounting for DAPO dynamic sampling.

verl only logs `train/num_gen_batches`; `response_length/*` and `perf/throughput` are computed on the
final (filtered + truncated) training batch, so discarded work is invisible. This class follows one
training step across all of its generation rounds and reports, per step:

  dapo/gen_rounds, dapo/gen_prompts, dapo/gen_responses
  dapo/valid_groups        groups with non-zero variance of the filter metric (kept)
  dapo/all_correct_groups  zero-variance groups that are all correct (acc == 1)
  dapo/all_wrong_groups    zero-variance groups that are all wrong   (acc == 0)
  dapo/surplus_groups      valid groups cut off when aligning the batch to train_batch_size
  dapo/acceptance_rate     valid_groups / gen_prompts
  tokens/attempted_response   all response tokens generated this step (generation cost)
  tokens/accepted_response    response tokens in the training batch   (training cost)
  tokens/filtered_response    response tokens of discarded zero-variance groups
  tokens/surplus_response     response tokens of valid groups dropped by the alignment cut
  tokens/attempted_prompt, tokens/attempted_prompt_unique, tokens/accepted_prompt
  dapo/clipped_responses_{attempted,filtered,accepted}  responses that hit max_response_length
  timing_s/gen_round_max, timing_s/gen_round_min

attempted = accepted + filtered + surplus holds for response tokens (checked in finalize()).
If DAPO_TOKEN_LOG is set, a richer JSON line per step (per-round detail) is appended to that file;
steps that die on the max_num_gen_batches cap are written there with status "cap_hit". Every record carries the
launch attempt id (DAPO_ATTEMPT) so a resumed run's duplicate steps can be told apart (keep the last per step).
Per round it also keeps verl's agent_loop timings (generation / streaming reward scoring), which verl itself only
logs for the last round of a multi-round step.
"""

import json
import os
import time
from collections import defaultdict

import numpy as np


def _resp_lengths(batch):
    resp_len = batch.batch["responses"].shape[-1]
    return batch.batch["attention_mask"][:, -resp_len:].sum(-1)


def _prompt_lengths(batch):
    resp_len = batch.batch["responses"].shape[-1]
    return batch.batch["attention_mask"][:, :-resp_len].sum(-1)


class StepTokenStats:
    def __init__(self, n_per_prompt: int, max_response_length: int, log_path: str | None = None):
        self.n = n_per_prompt
        self.max_len = max_response_length
        self.log_path = log_path or os.environ.get("DAPO_TOKEN_LOG")
        self.attempt = os.environ.get("DAPO_ATTEMPT")
        self.reset()

    def reset(self):
        self.c = defaultdict(float)
        self.rounds = []
        self._round_gen_start = None

    # -- generation round ---------------------------------------------------------------------
    def gen_timer_value(self, timing_raw):
        self._round_gen_start = timing_raw.get("gen", 0.0)

    def record_round(self, new_batch, timing_raw):
        """Call once per generation round, after rewards are attached and before filtering."""
        resp = _resp_lengths(new_batch)
        prompt = _prompt_lengths(new_batch)
        n_traj = len(new_batch)
        gen_s = timing_raw.get("gen", 0.0) - (self._round_gen_start or 0.0)
        self.c["gen_rounds"] += 1
        self.c["gen_prompts"] += n_traj // self.n
        self.c["gen_responses"] += n_traj
        self.c["attempted_response"] += float(resp.sum())
        self.c["attempted_prompt"] += float(prompt.sum())
        self.c["attempted_prompt_unique"] += float(prompt[:: self.n].sum())
        self.c["clipped_attempted"] += float((resp >= self.max_len).sum())
        rnd = {
            "prompts": n_traj // self.n,
            "response_tokens": int(resp.sum()),
            "max_response_len": int(resp.max()),
            "clipped": int((resp >= self.max_len).sum()),
            "gen_s": round(gen_s, 3),
        }
        # verl overwrites agent_loop/* in timing_raw every round; keep this round's copy
        for k, v in timing_raw.items():
            if k.startswith("agent_loop/"):
                try:
                    rnd[k] = float(v)
                except (TypeError, ValueError):
                    pass
        self.rounds.append(rnd)
        return resp

    def group_values(self, new_batch, key="acc"):
        """uid -> list of per-sample `key` values (used when filtering is off, e.g. GRPO / PPO)."""
        vals = new_batch.non_tensor_batch.get(key)
        if vals is None:
            return None
        out = defaultdict(list)
        for u, v in zip(new_batch.non_tensor_batch["uid"], vals, strict=True):
            out[u].append(float(v))
        return out

    def record_filter(self, new_batch, resp_lengths, kept_idxs, uid2vals, kept_uids, acc_key="acc"):
        """Classify groups of this round; resp_lengths come from record_round on the same new_batch."""
        kept_uids = set(kept_uids)
        uids = new_batch.non_tensor_batch["uid"]
        accs = new_batch.non_tensor_batch.get(acc_key)
        uid2acc = defaultdict(list)
        if accs is not None:
            for u, a in zip(uids, accs, strict=True):
                uid2acc[u].append(float(a))
        all_correct = all_wrong = 0
        for u, vals in uid2vals.items():
            if u in kept_uids:
                continue
            a = uid2acc.get(u)
            mean = float(np.mean(a)) if a else float(np.mean([float(v) for v in vals]))
            if mean >= 1.0 - 1e-6:
                all_correct += 1
            elif mean <= 1e-6:
                all_wrong += 1
        kept_mask = np.zeros(len(new_batch), dtype=bool)
        kept_mask[kept_idxs] = True
        resp = resp_lengths.cpu().numpy() if hasattr(resp_lengths, "cpu") else np.asarray(resp_lengths)
        self.c["valid_groups"] += len(kept_uids)
        self.c["all_correct_groups"] += all_correct
        self.c["all_wrong_groups"] += all_wrong
        self.c["filtered_response"] += float(resp[~kept_mask].sum())
        self.c["clipped_filtered"] += float((resp[~kept_mask] >= self.max_len).sum())
        if self.rounds:
            self.rounds[-1].update(valid_groups=len(kept_uids), all_correct=all_correct, all_wrong=all_wrong)

    def record_no_filter(self, new_batch, resp_lengths, uid2vals=None):
        """Filtering disabled (GRPO / PPO): everything generated is trained on. valid_groups still counts only the
        groups with non-zero acc variance, so acceptance_rate means the same thing for every algorithm (for GRPO
        it is the share of groups that carry a non-zero advantage)."""
        n_groups = len(new_batch) // self.n
        zero_var = all_correct = all_wrong = 0
        if uid2vals:
            for vals in uid2vals.values():
                if len(vals) > 1 and np.std(vals) == 0:
                    zero_var += 1
                    m = float(np.mean(vals))
                    all_correct += m >= 1.0 - 1e-6
                    all_wrong += m <= 1e-6
        self.c["valid_groups"] += n_groups - zero_var
        self.c["all_correct_groups"] += all_correct
        self.c["all_wrong_groups"] += all_wrong
        if self.rounds:
            self.rounds[-1].update(valid_groups=n_groups - zero_var, all_correct=all_correct, all_wrong=all_wrong)

    def record_surplus(self, dropped_batch):
        if dropped_batch is None or len(dropped_batch) == 0:
            return
        resp = _resp_lengths(dropped_batch)
        self.c["surplus_groups"] += len(dropped_batch) // self.n
        self.c["surplus_response"] += float(resp.sum())

    # -- end of step --------------------------------------------------------------------------
    def finalize(self, batch, step):
        resp = _resp_lengths(batch)
        prompt = _prompt_lengths(batch)
        self.c["accepted_response"] = float(resp.sum())
        self.c["accepted_prompt"] = float(prompt.sum())
        self.c["clipped_accepted"] = float((resp >= self.max_len).sum())
        c = self.c
        gap = c["attempted_response"] - (c["accepted_response"] + c["filtered_response"] + c["surplus_response"])
        gen_times = [r["gen_s"] for r in self.rounds] or [0.0]
        metrics = {
            "dapo/gen_rounds": c["gen_rounds"],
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
            "tokens/accounting_gap": gap,
            "tokens/attempted_prompt": c["attempted_prompt"],
            "tokens/attempted_prompt_unique": c["attempted_prompt_unique"],
            "tokens/accepted_prompt": c["accepted_prompt"],
            "dapo/clipped_responses_attempted": c["clipped_attempted"],
            "dapo/clipped_responses_filtered": c["clipped_filtered"],
            "dapo/clipped_responses_accepted": c["clipped_accepted"],
            "timing_s/gen_round_max": max(gen_times),
            "timing_s/gen_round_min": min(gen_times),
        }
        self.dump(step, "ok", metrics)
        return metrics

    def dump(self, step, status, metrics=None):
        if not self.log_path:
            return
        rec = {"step": step, "status": status, "attempt": self.attempt, "time": time.time(), "rounds": self.rounds,
               "counters": dict(self.c)}
        if metrics is not None:
            rec["metrics"] = metrics
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
