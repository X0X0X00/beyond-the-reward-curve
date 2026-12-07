# Copyright 2026 the authors of "Beyond the Reward Curve"
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Rollout schedulers for the Tail and Sorted ports: pure bookkeeping, no verl / Ray / torch imports.

  Tail   = RollPacker tail batching (arXiv 2509.21009 §3; reference code github.com/Farrrrland/RollPacker,
           roll/distributed/scheduler/multi_async_generate_scheduler.py, MultiAsyncDynamicSamplingScheduler)
  Sorted = SortedRL on-policy mode (arXiv 2603.23414 §3.1-3.2; no public code)

The trainer (sched/trainer.py) turns each RoundSpec into vLLM requests (one request per response), feeds every
request that comes back (finished or aborted) through RoundTracker.on_result, aborts what the tracker returns, and
builds the training batch from the groups in StepResult.kept.

Invariants:
  * complete groups only: a prompt yields a group only when n responses of ONE launch (one uid, one policy version)
    have finished; the DAPO filter and the advantage only ever see complete groups.
  * latest policy: all rounds of a step use that step's weights. Whatever is unfinished when a round stops is aborted,
    its tokens are discarded, and the prompt is regenerated from scratch (new uid) in a later round / step.
  * every generated token is accounted: each request ends in exactly one outcome
    (kept | filtered | extra | unfinished; kept later splits into accepted | surplus at the step level).
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

KEPT, FILTERED, EXTRA, UNFINISHED = "kept", "filtered", "extra", "unfinished"


@dataclass
class PromptItem:
    key: int  # unique per draw from the dataset (monotonic)
    row: Any = None  # payload, opaque here (a single-row DataProto in the trainer)
    index: int = -1  # dataset index (extra_info.index), for the ledger
    defers: int = 0  # times launched and left unfinished (aborted when its round stopped)
    first_step: int = -1


@dataclass
class RoundSpec:
    kind: str  # "short" | "long" (Tail), "sorted" (Sorted)
    prompts: list
    n_launch: int  # responses launched per prompt (> n only in Tail short rounds)
    stop_complete: Optional[int] = None  # stop once this many groups are complete
    stop_accepted: Optional[int] = None  # stop once this many complete groups pass the filter


def std_filter(values) -> bool:
    """DAPO dynamic sampling, as in recipe/dapo/dapo_ray_trainer.py: keep a group if its metric varies."""
    return len(values) == 1 or float(np.std(values)) > 0


def keep_all(values) -> bool:
    return True


class RoundTracker:
    """One round: requests are laid out prompt-major (request i belongs to prompt i // n_launch, like verl's
    repeat(interleave=True)). A prompt completes when its first n finished responses are in; the rest of its
    requests are then aborted (speculative extras, Tail only)."""

    def __init__(self, spec: RoundSpec, n: int, keep_fn: Callable = keep_all):
        assert spec.n_launch >= n
        self.spec, self.n, self.keep_fn = spec, n, keep_fn
        self.R = spec.n_launch
        self.num_requests = len(spec.prompts) * self.R
        self.inflight = set(range(self.num_requests))
        self.finished = [[] for _ in spec.prompts]  # finished request ids per prompt, completion order
        self.complete = {}  # prompt position -> its group (first n finished request ids)
        self.kept, self.filtered = [], []  # prompt positions, completion order
        self.values = {}
        self.tokens = {}
        self.came_back_aborted = set()
        self.stopped = False

    def prompt_of(self, req: int) -> int:
        return req // self.R

    def requests_of(self, p: int):
        return range(p * self.R, (p + 1) * self.R)

    def on_result(self, req: int, tokens: int, finished: bool, value=None):
        """Feed one returned request. finished=False means it came back aborted (partial tokens).
        Returns (request ids to abort now, whether the round should stop)."""
        assert req in self.inflight, f"request {req} returned twice"
        self.inflight.discard(req)
        self.tokens[req] = int(tokens)
        if not finished:
            self.came_back_aborted.add(req)
            return [], False
        p = self.prompt_of(req)
        self.values[req] = value
        self.finished[p].append(req)
        if self.stopped or p in self.complete or len(self.finished[p]) < self.n:
            return [], False
        group = self.finished[p][: self.n]
        self.complete[p] = group
        (self.kept if self.keep_fn([self.values[r] for r in group]) else self.filtered).append(p)
        s = self.spec
        if (s.stop_complete is not None and len(self.complete) >= s.stop_complete) or (
            s.stop_accepted is not None and len(self.kept) >= s.stop_accepted
        ):
            self.stopped = True
            return sorted(self.inflight), True
        return [r for r in self.requests_of(p) if r in self.inflight], False

    def finalize(self) -> "RoundResult":
        assert not self.inflight, f"{len(self.inflight)} requests still in flight"
        outcome = {}
        for p in range(len(self.spec.prompts)):
            grp = set(self.complete.get(p, ()))
            for r in self.requests_of(p):
                if p not in self.complete:
                    outcome[r] = UNFINISHED
                elif r in grp:
                    outcome[r] = KEPT if p in self.kept else FILTERED
                else:
                    outcome[r] = EXTRA
        unfinished = [p for p in range(len(self.spec.prompts)) if p not in self.complete]
        return RoundResult(
            spec=self.spec,
            kept=[(p, self.complete[p]) for p in self.kept],
            filtered=[(p, self.complete[p]) for p in self.filtered],
            unfinished=unfinished,
            outcome=outcome,
            tokens=dict(self.tokens),
            came_back_aborted=set(self.came_back_aborted),
            values=dict(self.values),
        )


@dataclass
class RoundResult:
    spec: RoundSpec
    kept: list  # [(prompt position, [request ids])]
    filtered: list
    unfinished: list  # prompt positions
    outcome: dict  # request id -> KEPT | FILTERED | EXTRA | UNFINISHED
    tokens: dict  # request id -> generated response tokens
    came_back_aborted: set
    values: dict
    payload: Any = None  # trainer-side data for building the batch (request rows, outputs, uids)

    @property
    def n_complete(self) -> int:
        return len(self.kept) + len(self.filtered)

    def tokens_by_outcome(self) -> dict:
        out = {KEPT: 0, FILTERED: 0, EXTRA: 0, UNFINISHED: 0}
        for r, o in self.outcome.items():
            out[o] += self.tokens.get(r, 0)
        return out


@dataclass
class StepResult:
    kept: list = field(default_factory=list)  # [(RoundResult, prompt position, [request ids])], first P
    surplus: list = field(default_factory=list)  # kept groups beyond P (dropped, like sync's surplus cut)
    rounds: list = field(default_factory=list)  # RoundResult per round


class CapHit(Exception):
    def __init__(self, msg, rounds):
        super().__init__(msg)
        self.rounds = rounds


def collect_step(policy, source, step: int, P: int, cap: int, run_round: Callable,
                 after_round: Optional[Callable] = None) -> StepResult:
    """Run rounds until P complete groups pass the filter (exactly like sync: GRPO/PPO keep every complete group).

    Cap (DAPO max_num_gen_batches), defined so it means the same as in sync, where one gen batch = P complete groups:
    a step may complete at most cap * P groups; if it still has fewer than P accepted groups, the run dies (CAPHIT).
    For Tail this is the same as "at most cap rounds" (every round completes at most P groups)."""
    res = StepResult()
    kept, completed = [], 0
    while len(kept) < P:
        budget = cap * P - completed if cap > 0 else None
        if (budget is not None and budget <= 0) or len(res.rounds) >= 4 * max(cap, 6):
            raise CapHit(
                f"num_gen_batches={len(res.rounds)} (complete groups {completed}) >= max_num_gen_batches={cap}:"
                f" only {len(kept)} < {P} groups kept. Generated too many.",
                res.rounds,
            )
        spec = policy.next_round(step, first_round=not res.rounds, need=P - len(kept), budget=budget, source=source)
        rr = run_round(spec)
        policy.end_round(spec, rr, step)
        if after_round is not None:
            after_round(rr)
        res.rounds.append(rr)
        completed += rr.n_complete
        kept.extend((rr, p, grp) for p, grp in rr.kept)
    res.kept, res.surplus = kept[:P], kept[P:]
    return res


class TailPolicy:
    """RollPacker tail batching.

    Per step: if the long-prompt queue Q holds >= P prompts, the step's first round is a LONG round (the P oldest
    queued prompts, n responses each, no early stop). Otherwise a SHORT round: floor(eta_p * P) fresh prompts,
    floor(eta_r * n) responses each; a prompt completes with its first n finished responses (its extras are aborted);
    the round stops when gen_batch prompts are complete and everything still running is aborted. Prompts are put in Q
    when launched and leave Q when they complete (artifact MS L537-553, L1132-1135), so unfinished prompts stay in Q.
    DAPO (paper §7): zero-variance groups are discarded and never re-queued; if fewer than P groups pass the filter,
    the step continues with more short rounds (each counts as a gen batch).
    """

    def __init__(self, P: int, n: int, eta_prompts: float = 1.25, eta_responses: float = 1.25, gen_batch: int = 0):
        self.P, self.n = P, n
        self.P_spec = int(eta_prompts * P)
        self.n_spec = max(n, int(eta_responses * n))
        self.gen_batch = gen_batch or P
        self.queue = OrderedDict()  # key -> PromptItem, insertion (= first launch) order

    def next_round(self, step, first_round, need, budget, source) -> RoundSpec:
        if first_round and len(self.queue) >= self.P:
            keys = list(self.queue)[: self.P]
            prompts = [self.queue.pop(k) for k in keys]
            stop = budget if budget is not None and budget < self.P else None
            return RoundSpec("long", prompts, self.n, stop_complete=stop)
        prompts = source.take(self.P_spec, step)
        for p in prompts:
            self.queue[p.key] = p
        stop = self.gen_batch if budget is None else min(self.gen_batch, budget)
        return RoundSpec("short", prompts, self.n_spec, stop_complete=stop)

    def end_round(self, spec: RoundSpec, rr: RoundResult, step: int):
        done = {p for p, _ in rr.kept} | {p for p, _ in rr.filtered}
        for pos, item in enumerate(spec.prompts):
            if pos in done:
                self.queue.pop(item.key, None)
            else:
                item.defers += 1
                self.queue[item.key] = item  # short: already queued; long round cut by the cap: back at the end

    def state_dict(self):
        return {"queue": list(self.queue.values())}

    def load_state_dict(self, sd):
        self.queue = OrderedDict((p.key, p) for p in sd["queue"])

    def pending(self) -> int:
        return len(self.queue)


class SortedPolicy:
    """SortedRL on-policy mode.

    A buffer of group_batches * P prompts is loaded only when the previous one is used up ("cache-aware loading").
    Each step launches every pending buffer prompt (n responses each) and stops once P complete groups pass the filter
    (GRPO/PPO: P complete groups); everything still running is aborted, its partial tokens discarded, and those prompts
    stay pending and are regenerated from scratch next step with the new weights (§3.2, on-policy mode). With
    group_batches=4 the in-flight load per step is 4P, 3P, 2P, P, the last step of a group waits for its slowest prompt.
    DAPO: a filtered (zero-variance) group consumes its prompt. If the buffer runs dry before P groups are kept, the
    next buffer is loaded within the same step (same weights, so still on-policy).
    """

    def __init__(self, P: int, n: int, group_batches: int = 4):
        self.P, self.n, self.G = P, n, group_batches
        self.buffer = []  # pending PromptItems, load order

    def next_round(self, step, first_round, need, budget, source) -> RoundSpec:
        if not self.buffer:
            self.buffer = source.take(self.G * self.P, step)
        return RoundSpec("sorted", list(self.buffer), self.n, stop_complete=budget, stop_accepted=need)

    def end_round(self, spec: RoundSpec, rr: RoundResult, step: int):
        done = {p for p, _ in rr.kept} | {p for p, _ in rr.filtered}
        keep = []
        for pos, item in enumerate(spec.prompts):
            if pos not in done:
                item.defers += 1
                keep.append(item)
        self.buffer = keep

    def state_dict(self):
        return {"buffer": list(self.buffer)}

    def load_state_dict(self, sd):
        self.buffer = list(sd["buffer"])

    def pending(self) -> int:
        return len(self.buffer)


def make_policy(mode: str, P: int, n: int, cfg) -> object:
    get = (lambda k, d: cfg.get(k, d)) if cfg is not None else (lambda k, d: d)
    if mode == "tail":
        return TailPolicy(P, n, eta_prompts=float(get("eta_prompts", 1.25)),
                          eta_responses=float(get("eta_responses", 1.25)), gen_batch=int(get("gen_batch", 0)))
    if mode == "sorted":
        return SortedPolicy(P, n, group_batches=int(get("group_batches", 4)))
    raise ValueError(f"unknown scheduler mode {mode!r} (sync uses the stock RayDAPOTrainer)")
