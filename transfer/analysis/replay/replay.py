"""Fixed-workload replay of GRPO rollout rounds on real vLLM engines (one engine process per GPU).

Engine configuration is the training one (vLLM 0.24, TP=1, bf16, gpu_memory_utilization 0.7, max_num_seqs 256,
chunked prefill, prefix caching, sleep mode, processed_logprobs, FCFS, FULL_AND_PIECEWISE CUDA graphs) and every
response is its own n=1 request with logprobs=0, temperature 1, top_p 1, top_k -1, its length forced with
ignore_eos and max_tokens. Routing follows verl's global balancer: the engine with the fewest in-flight requests,
random tie-break. The prefix cache is reset before every step, as at each training wake-up.

Modes
  trace   Replays the recorded rounds of one run: same prompts, responses per prompt and request order. Tail/Sorted
          order is rebuilt exactly as the trainer drew it (default_rng([data.seed, step, round]) over prompts, each
          prompt's requests consecutive) and checked against the ledger's submit times. A request that finished in
          training gets its recorded token count; one aborted in training gets the cap and is stopped by the same
          RoundTracker rules, closed loop on the replay's own arrival order. Sync steps are one round of P x n in
          verl's dispatch order (prompt-major rows in a seeded prompt order, split into 8 contiguous worker chunks
          that arrive interleaved), with the lengths reconstructed by extract_workload.py.
  policy  Runs the real Sync, Tail and Sorted policies (verl/recipe/dapo/sched/policies.py, imported unchanged)
          from step 1 against a length oracle built from a Sync run: each prompt carries the n lengths Sync gave
          it. The pool is shuffled once (seed 20261221 + --seed, the same for every schedule) and a wrap raises.
          A first launch uses a permutation of the prompt's n lengths; extra responses (Tail launches 10) resample
          them. A relaunch of a deferred prompt (--relaunch fresh, default) keeps each base length with
          probability w = n*rho/(1+(n-1)*rho), rho the between-prompt share of length variance in the pool, and
          otherwise draws from the pooled lengths; --relaunch same reuses the n lengths (an upper bound).

Known deviations from training: the replay hands a round to the engines in one burst (training spreads it over
0.4-2.4 s of single Ray calls), has no reward or Ray return latency (median about 33 ms in training), and runs
the base model weights (forced lengths make the content irrelevant to the work). Request duration (Eq. idle) is
coordinator receive time from the round start. No text is written out.
"""
import argparse, importlib.util, json, math, multiprocessing as mp, os, queue, random, time

import numpy as np

STATS0 = dict(iters=0, gen_tokens=0, preempted=0, running_sum=0, waiting_sum=0, kv_max=0.0,
              t_first=None, t_last=None)


# ----------------------------------------------------------------------------------------------------- engine side
def engine_worker(k, gpu, eargs, cmd_q, res_q, env):
    try:
        _engine_worker(k, gpu, eargs, cmd_q, res_q, env)
    except BaseException as e:  # startup or loop failure: tell the coordinator instead of hanging it
        res_q.put(("error", (k, None, repr(e))))
        raise


def _engine_worker(k, gpu, eargs, cmd_q, res_q, env):
    import asyncio
    os.environ.update(env)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.loggers import StatLoggerBase

    stats = dict(STATS0)

    class IterLog(StatLoggerBase):
        def __init__(self, vllm_config, engine_index=0):
            pass

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
            if iteration_stats is not None:
                stats["iters"] += 1
                stats["gen_tokens"] += iteration_stats.num_generation_tokens
                stats["preempted"] += iteration_stats.num_preempted_reqs
                ts = iteration_stats.iteration_timestamp
                if stats["t_first"] is None:
                    stats["t_first"] = ts
                stats["t_last"] = ts
            if scheduler_stats is not None:
                stats["running_sum"] += scheduler_stats.num_running_reqs
                stats["waiting_sum"] += scheduler_stats.num_waiting_reqs
                stats["kv_max"] = max(stats["kv_max"], scheduler_stats.kv_cache_usage)

        def log_engine_initialized(self):
            pass

    parent = mp.parent_process()

    def get_cmd():
        try:
            return cmd_q.get(timeout=30)
        except queue.Empty:
            return ("tick", None)

    async def main():
        eng = AsyncLLM.from_engine_args(AsyncEngineArgs(**eargs), usage_context=UsageContext.OPENAI_API_SERVER,
                                        stat_loggers=[IterLog])
        cc = eng.vllm_config.cache_config
        res_q.put(("ready", dict(engine=k, gpu=str(gpu), num_gpu_blocks=cc.num_gpu_blocks, block_size=cc.block_size)))
        cancelled = set()
        loop = asyncio.get_running_loop()

        async def run(rid, ids, L):
            t0 = time.time()
            try:
                if rid in cancelled:
                    res_q.put(("done", (k, rid, 0, False, t0, time.time(), 0)))
                    return
                sp = SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=-1, repetition_penalty=1.0,
                                    max_tokens=int(L), ignore_eos=True, logprobs=0)
                final = None
                async for out in eng.generate(TokensPrompt(prompt_token_ids=ids), sp, rid):
                    final = out
                c = final.outputs[0] if (final is not None and final.outputs) else None
                n = len(c.token_ids) if c is not None else 0
                finished = c is not None and c.finish_reason not in (None, "abort")
                cached = (getattr(final, "num_cached_tokens", 0) or 0) if final is not None else 0
                res_q.put(("done", (k, rid, n, finished, t0, time.time(), cached)))
            except Exception as e:
                res_q.put(("error", (k, rid, repr(e))))

        async def abort(ids):
            try:
                ids = [i for i in ids if i not in cancelled]
                cancelled.update(ids)
                if not ids:
                    return
                await eng.abort(ids)
                for d in (0.05, 0.5, 2.0):
                    await asyncio.sleep(d)
                    live = [i for i in ids if i in eng.output_processor.external_req_ids]
                    if live:
                        await eng.abort(live)
            except Exception as e:
                res_q.put(("error", (k, None, "abort: " + repr(e))))

        tasks = set()
        while True:
            cmd, arg = await loop.run_in_executor(None, get_cmd)
            if cmd == "tick":
                if parent is not None and not parent.is_alive():
                    break
                continue
            if cmd == "submit":
                for rid, ids, L in arg:
                    t = asyncio.create_task(run(rid, ids, L))
                    tasks.add(t)
                    t.add_done_callback(tasks.discard)
            elif cmd == "abort":
                t = asyncio.create_task(abort(arg))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
            elif cmd == "reset":
                cancelled.clear()
                await eng.reset_prefix_cache()
                snap = dict(stats, engine=k)
                stats.clear()
                stats.update(STATS0)
                res_q.put(("reset", snap))
            elif cmd == "stop":
                break
        eng.shutdown()

    asyncio.run(main())


def fake_worker(k, gpu, eargs, cmd_q, res_q, env):
    """CPU stand-in for dry runs: a request takes L * 0.2 ms of wall time and can be aborted."""
    import asyncio
    stats = dict(STATS0)

    async def main():
        res_q.put(("ready", dict(engine=k, gpu=str(gpu), num_gpu_blocks=None, block_size=None, fake=True)))
        cancelled, loop, tasks = set(), asyncio.get_running_loop(), set()

        async def run(rid, ids, L):
            t0, done = time.time(), 0
            while done < L and rid not in cancelled:
                step = min(64, L - done)
                await asyncio.sleep(step * 0.0002)
                done += step
            res_q.put(("done", (k, rid, done, done >= L and rid not in cancelled, t0, time.time(), 0)))

        while True:
            try:
                cmd, arg = await loop.run_in_executor(None, lambda: cmd_q.get(timeout=30))
            except queue.Empty:
                continue
            if cmd == "submit":
                for rid, ids, L in arg:
                    t = asyncio.create_task(run(rid, ids, L)); tasks.add(t); t.add_done_callback(tasks.discard)
            elif cmd == "abort":
                cancelled.update(arg)
            elif cmd == "reset":
                cancelled.clear(); res_q.put(("reset", dict(stats, engine=k)))
            elif cmd == "stop":
                break

    asyncio.run(main())


# ------------------------------------------------------------------------------------------------ coordinator side
class Engines:
    def __init__(self, gpus, eargs, env, seed, startup_timeout=1200, fake=False):
        ctx = mp.get_context("spawn")
        self.res_q = ctx.Queue()
        self.cmd_q = [ctx.Queue() for _ in gpus]
        self.procs = []
        for k, g in enumerate(gpus):
            ea = dict(eargs, seed=int(eargs.get("seed", 1)) + k)  # verl: replica_rank + seed
            # engines spawn their own children, so these workers cannot be daemons
            target = fake_worker if fake else engine_worker
            p = ctx.Process(target=target, args=(k, g, ea, self.cmd_q[k], self.res_q, env), daemon=False)
            p.start()
            self.procs.append(p)
        self.info = [None] * len(gpus)
        deadline = time.time() + startup_timeout
        while any(x is None for x in self.info):
            kind, arg = self.get(deadline=deadline)
            assert kind == "ready", kind
            self.info[arg["engine"]] = arg
        self.rng = random.Random(seed)
        self.inflight = [0] * len(gpus)
        self.where = {}

    def get(self, deadline=None):
        """Next engine message; raise on an engine error, a dead engine process or the deadline."""
        while True:
            try:
                kind, arg = self.res_q.get(timeout=10)
            except queue.Empty:
                dead = [(k, p.exitcode) for k, p in enumerate(self.procs) if p.exitcode is not None]
                if dead:
                    raise RuntimeError(f"engine process exited: {dead}")
                if deadline is not None and time.time() > deadline:
                    raise TimeoutError("engines did not answer in time")
                continue
            if kind == "error":
                raise RuntimeError(f"engine error: {arg}")
            return kind, arg

    def route(self, rid):
        m = min(self.inflight)
        k = self.rng.choice([i for i, c in enumerate(self.inflight) if c == m])
        self.inflight[k] += 1
        self.where[rid] = k
        return k

    def submit(self, reqs):
        per = [[] for _ in self.cmd_q]
        for rid, ids, L in reqs:
            per[self.route(rid)].append((rid, ids, L))
        for k, b in enumerate(per):
            if b:
                self.cmd_q[k].put(("submit", b))

    def abort(self, rids):
        per = {}
        for r in rids:
            if r in self.where:
                per.setdefault(self.where[r], []).append(r)
        for k, b in per.items():
            self.cmd_q[k].put(("abort", b))

    def returned(self, rid):
        k = self.where.pop(rid)
        self.inflight[k] -= 1
        return k

    def reset(self):
        for q in self.cmd_q:
            q.put(("reset", None))
        st = [None] * len(self.cmd_q)
        while any(x is None for x in st):
            kind, arg = self.get(deadline=time.time() + 600)
            assert kind == "reset", kind
            st[arg["engine"]] = arg
        return st

    def stop(self):
        for q in self.cmd_q:
            try:
                q.put(("stop", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=60)
        for p in self.procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=20)
            if p.is_alive():
                p.kill()


def load_policies(repo):
    path = os.path.join(repo, "verl", "recipe", "dapo", "sched", "policies.py")
    spec = importlib.util.spec_from_file_location("sched_policies", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Row:
    """Stand-in prompt item for trace and warm-up rounds: RoundTracker only needs .index (the train row)."""

    def __init__(self, r):
        self.index = r


def sync_dispatch_order(P, n, rng, workers=8):
    """verl Sync: rows prompt-major (repeat interleave) in dataloader order, chunk(8) over the agent-loop workers,
    each worker submitting its rows concurrently -> arrivals interleave across the chunks."""
    rows = [int(p) * n + j for p in rng.permutation(P) for j in range(n)]
    C = math.ceil(len(rows) / workers)
    chunks = [rows[c * C:(c + 1) * C] for c in range(workers)]
    return [ch[i] for i in range(C) for ch in chunks if i < len(ch)]


class Replayer:
    def __init__(self, engines, pol, prompt_ids, P, n, cap):
        self.E, self.pol, self.prompt_ids, self.P, self.n, self.cap = engines, pol, prompt_ids, P, n, cap
        self.uid = 0

    def run_round(self, spec, lengths_of, order, tag):
        """spec: policies.RoundSpec; lengths_of(prompt position, j) -> forced length; order: request ids in submit
        order. Returns (RoundResult, record)."""
        pol = self.pol
        tracker = pol.RoundTracker(spec, self.n, pol.keep_all)
        R = spec.n_launch
        assert sorted(order) == list(range(tracker.num_requests)), "order must be a permutation of the requests"
        rids = [f"{tag}-{self.uid}-{i}" for i in range(tracker.num_requests)]
        self.uid += 1
        rid_to_i = {r: i for i, r in enumerate(rids)}
        reqs, forced = [], {}
        for i in order:
            p = i // R
            L = int(lengths_of(p, i % R))
            assert 1 <= L <= self.cap, L
            reqs.append((rids[i], self.prompt_ids[spec.prompts[p].index], L))
            forced[rids[i]] = L
        t_ret = np.zeros(len(rids))
        eng_of = np.zeros(len(rids), dtype=int)
        cached = np.zeros(len(rids))
        prompt_tokens = sum(len(x[1]) for x in reqs)
        mismatch = 0
        t0 = time.time()
        self.E.submit(reqs)
        t_submitted = time.time() - t0
        back, t_stop = 0, None
        while back < len(rids):
            kind, (k, rid, ntok, finished, w_sub, w_ret, ncached) = self.E.get(deadline=time.time() + 3600)
            assert kind == "done", kind
            i = rid_to_i[rid]
            eng_of[i] = self.E.returned(rid)
            t_ret[i] = time.time() - t0
            cached[i] = ncached
            if finished and ntok != forced[rid]:
                mismatch += 1
            back += 1
            aborts, stop = tracker.on_result(i, ntok, finished, None)
            if stop and t_stop is None:
                t_stop = time.time() - t0
            if aborts:
                self.E.abort([rids[j] for j in aborts])
        end = time.time() - t0
        rr = tracker.finalize()
        by = rr.tokens_by_outcome()
        tok = np.array([rr.tokens[i] for i in range(len(rids))])
        per_engine = [dict(requests=int((eng_of == e).sum()), tokens=int(tok[eng_of == e].sum()),
                           last_return_s=float(t_ret[eng_of == e].max()) if (eng_of == e).any() else None)
                      for e in range(len(self.E.procs))]
        rec = dict(kind=spec.kind, n_prompts=len(spec.prompts), n_launch=R, n_requests=len(rids),
                   wall_s=end, stop_s=t_stop, submitted_s=t_submitted,
                   tokens=int(tok.sum()), tokens_by_outcome={k_: int(v) for k_, v in by.items()},
                   n_aborted=len(rr.came_back_aborted), n_complete=rr.n_complete, n_kept=len(rr.kept),
                   mean_d=float(t_ret.mean()), max_d=float(t_ret.max()), prompt_tokens=int(prompt_tokens),
                   cached_tokens=int(cached.sum()), len_mismatch=int(mismatch), per_engine=per_engine)
        return rr, rec


class OracleSource:
    """PromptSource stand-in over a shuffled Sync length pool [(train row, [n lengths]), ...]; a wrap raises."""

    def __init__(self, pol, pool):
        self.pol, self.pool, self.pos, self.key = pol, pool, 0, 0

    def take(self, k, step):
        if self.pos + k > len(self.pool):
            raise RuntimeError(f"length pool exhausted at step {step}: need {self.pos + k}, have {len(self.pool)}")
        out = []
        for row, lens in self.pool[self.pos:self.pos + k]:
            out.append(self.pol.PromptItem(key=self.key, row=list(lens), index=row, first_step=step))
            self.key += 1
        self.pos += k
        return out


def icc(pool):
    """Between-prompt share of length variance (one-way ANOVA intraclass correlation)."""
    groups = [np.asarray(l, float) for _, l in pool]
    n = len(groups[0])
    grand = np.mean([g.mean() for g in groups])
    msb = n * np.sum([(g.mean() - grand) ** 2 for g in groups]) / (len(groups) - 1)
    msw = np.sum([((g - g.mean()) ** 2).sum() for g in groups]) / (len(groups) * (n - 1))
    return float(max(0.0, (msb - msw) / (msb + (n - 1) * msw)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["trace", "policy"], required=True)
    ap.add_argument("--workload", required=True, help="trace: the run's workload JSON; policy: the Sync workload JSON")
    ap.add_argument("--schedule", choices=["sync", "tail", "sorted"], required=True)
    ap.add_argument("--steps", default="1-10", help="trace: recorded steps to replay; policy: must start at 1")
    ap.add_argument("--pool-steps", default=None, help="policy: Sync steps used as the length pool (default: all)")
    ap.add_argument("--relaunch", choices=["fresh", "same"], default="fresh")
    ap.add_argument("--keep-w", type=float, default=None, help="policy, fresh: use this w instead of the pool's own")
    ap.add_argument("--cut", type=int, default=None,
                    help="policy: truncate every pool length at this value; w stays that of the uncut pool")
    ap.add_argument("--regroup", action="store_true",
                    help="policy: shuffle all pool lengths across prompts; w stays that of the original pool")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cap", type=int, required=True)
    ap.add_argument("--mnbt", type=int, required=True)
    ap.add_argument("--P", type=int, default=128)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fake-engine", action="store_true", help="CPU dry run with a simulated engine")
    a = ap.parse_args()
    lo, hi = map(int, a.steps.split("-"))
    if a.mode == "policy" and lo != 1:
        raise SystemExit("policy mode simulates from step 1 (policies start with empty queues)")
    gpus = [g for g in a.gpus.split(",") if g != ""]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible and not a.fake_engine:  # Determined may expose its devices as a list (indices or UUIDs): map our indices onto it
        devs = visible.split(",")
        gpus = [devs[int(g)] for g in gpus]

    pol = load_policies(a.repo)
    wl = json.load(open(a.workload))
    steps_wl = {int(k): v for k, v in wl["steps"].items()}

    # chat-templated prompt ids, as the agent loop builds them; tokenise only the rows used
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    tok = AutoTokenizer.from_pretrained(a.model)
    table = pq.read_table(a.train, columns=["prompt"]).to_pylist()
    need = set()
    for v in steps_wl.values():
        need.update(v.get("prompts", []))
        for r in v.get("rounds", []):
            need.update(r["prompts"])
    prompt_ids = {}
    for row in sorted(need):
        ids = tok.apply_chat_template(table[row]["prompt"], add_generation_prompt=True, tokenize=True,
                                      return_dict=False)
        ids = list(ids)
        assert ids and all(isinstance(t, int) for t in ids), "chat template did not return token ids"
        prompt_ids[row] = ids

    env = {"VLLM_DISABLE_COMPILE_CACHE": "1", "VLLM_LOGGING_LEVEL": "INFO", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
           "VLLM_NO_USAGE_STATS": "1", "TOKENIZERS_PARALLELISM": "false"}
    eargs = dict(model=a.model, dtype="bfloat16", load_format="auto", distributed_executor_backend="mp",
                 tensor_parallel_size=1, seed=1, max_model_len=32768, max_num_seqs=256, enable_chunked_prefill=True,
                 max_num_batched_tokens=a.mnbt, enable_prefix_caching=True, enable_sleep_mode=True,
                 logprobs_mode="processed_logprobs", enforce_eager=False, gpu_memory_utilization=0.7,
                 disable_log_stats=False, scheduling_policy="fcfs",
                 compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"},
                 override_generation_config={"temperature": 1.0, "top_k": -1, "top_p": 1.0,
                                             "repetition_penalty": 1.0, "max_new_tokens": a.cap})
    out = dict(mode=a.mode, schedule=a.schedule, workload=os.path.basename(a.workload), gpus=gpus, seed=a.seed,
               cap=a.cap, mnbt=a.mnbt, relaunch=a.relaunch if a.mode == "policy" else None, steps={},
               cpu_count=os.cpu_count(),
               affinity=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)

    def write():
        json.dump(out, open(a.out + ".tmp", "w"))
        os.replace(a.out + ".tmp", a.out)

    t_start = time.time()
    E = None
    try:
        E = Engines(gpus, eargs, env, a.seed, fake=a.fake_engine)
        out["engines"], out["startup_s"] = E.info, time.time() - t_start
        rep = Replayer(E, pol, prompt_ids, a.P, a.n, a.cap)

        # warm-up, not measured: one full-size round (P x n) at the workload's own lengths
        first = steps_wl[min(steps_wl)]
        if "prompts" in first:
            wrows, wlen = first["prompts"][:a.P], [l for g in first["lengths"][:a.P] for l in g]
        else:
            r0 = first["rounds"][0]
            wrows = r0["prompts"][:a.P]
            wlen = [t for t, f in zip(r0["req_tokens"], r0["req_finished"]) if f and t > 0] or [256]
        wspec = pol.RoundSpec("warm", [_Row(r) for r in wrows], a.n)
        _, wrec = rep.run_round(wspec, lambda p, j: wlen[(p * a.n + j) % len(wlen)],
                                list(range(len(wrows) * a.n)), "warm")
        out["warmup"] = dict(round=wrec, engine_stats=E.reset())
        write()

        if a.mode == "trace":
            train_seed = wl.get("data_seed") or 1
            out["train_seed"] = train_seed
            for s in range(lo, hi + 1):
                if s not in steps_wl:
                    continue
                v = steps_wl[s]
                recs = []
                if a.schedule == "sync":
                    spec = pol.RoundSpec("sync", [_Row(r) for r in v["prompts"]], v["n"])
                    L = v["lengths"]
                    order = sync_dispatch_order(len(v["prompts"]), v["n"], np.random.default_rng([a.seed, s, 0]))
                    _, rec = rep.run_round(spec, lambda p, j: L[p][j], order, f"t{s}")
                    recs.append(rec)
                else:
                    kept = 0
                    for r in v["rounds"]:
                        R = r["n_launch"]
                        stop = (dict(stop_complete=a.P) if r["kind"] == "short" else
                                {} if r["kind"] == "long" else dict(stop_accepted=a.P - kept))
                        spec = pol.RoundSpec(r["kind"], [_Row(x) for x in r["prompts"]], R, **stop)
                        perm = np.random.default_rng([train_seed, s, r["round"]]).permutation(len(r["prompts"]))
                        order = [int(p) * R + j for p in perm for j in range(R)]
                        sub = np.asarray(r["req_submit_s"])[order]
                        order_ok = bool(np.all(np.diff(sub) >= 0))
                        if not order_ok:  # fall back to prompt blocks ordered by their first submit time
                            first_t = [min(r["req_submit_s"][p * R:(p + 1) * R]) for p in range(len(r["prompts"]))]
                            order = [int(p) * R + j for p in np.argsort(first_t, kind="stable") for j in range(R)]
                        toks, fin = r["req_tokens"], r["req_finished"]
                        rr, rec = rep.run_round(
                            spec, lambda p, j, R=R, toks=toks, fin=fin:
                            (toks[p * R + j] if fin[p * R + j] and toks[p * R + j] > 0 else a.cap),
                            order, f"t{s}r{r['round']}")
                        kept += len(rr.kept)
                        gen_end = [x for x in (r.get("req_gen_end_s") or []) if x is not None]
                        rec["recorded"] = dict(
                            end_s=r["end_s"], stop_s=r["stop_s"], tokens=int(sum(toks)),
                            engine_end_s=max(gen_end) if gen_end else None, submitted_s=r["submitted_s"],
                            order_ok=order_ok,
                            tokens_by_outcome={o: int(sum(t for t, oo in zip(toks, r["req_outcome"]) if oo == o))
                                               for o in ("kept", "filtered", "extra", "unfinished")})
                        recs.append(rec)
                out["steps"][s] = dict(rounds=recs, gen_s=sum(x["wall_s"] for x in recs),
                                       measured=v.get("measured", {}), engine_stats=E.reset())
                write()
        else:
            pool_lo, pool_hi = map(int, (a.pool_steps or f"{min(steps_wl)}-{max(steps_wl)}").split("-"))
            pool = []
            for s in range(pool_lo, pool_hi + 1):
                v = steps_wl.get(s)
                if v is not None:
                    pool.extend(zip(v["prompts"], v["lengths"]))
            random.Random(20261221 + a.seed).shuffle(pool)  # same order for every schedule at this seed
            rho = icc(pool)
            w = a.n * rho / (1 + (a.n - 1) * rho)
            if a.keep_w is not None:
                w = a.keep_w
            if a.regroup:
                f = [l for _, ls in pool for l in ls]
                random.Random(20261222).shuffle(f)
                pool = [(row, f[i * a.n:(i + 1) * a.n]) for i, (row, _) in enumerate(pool)]
            if a.cut is not None:
                pool = [(row, [min(a.cut, l) for l in ls]) for row, ls in pool]
            flat = [l for _, ls in pool for l in ls]
            out.update(pool_prompts=len(pool), pool_steps=[pool_lo, pool_hi], rho=rho, keep_w=w, cut=a.cut,
                       regroup=a.regroup, rho_replayed=icc(pool), pool_mean=float(np.mean(flat)),
                       pool_at_max=float(np.mean(np.asarray(flat) >= max(flat))))
            src = OracleSource(pol, pool)
            n, P = a.n, a.P

            def lengths_for(spec, s, rnd):
                rng = np.random.default_rng([a.seed, s, rnd])
                table_, relaunched = [], 0
                for item in spec.prompts:
                    base = list(item.row)
                    if item.defers > 0:
                        relaunched += 1
                        if a.relaunch == "fresh":
                            base = [b if rng.random() < w else flat[int(rng.integers(len(flat)))] for b in base]
                    ls = [base[k] for k in rng.permutation(len(base))]
                    while len(ls) < spec.n_launch:
                        ls.append(base[int(rng.integers(len(base)))])
                    table_.append([max(1, min(a.cap, int(x))) for x in ls])
                return table_, relaunched

            def order_for(spec, s, rnd):  # trainer.py: seeded prompt permutation, a prompt's requests consecutive
                rng = np.random.default_rng([a.seed, s, rnd, 1])
                R = spec.n_launch
                return [int(p) * R + j for p in rng.permutation(len(spec.prompts)) for j in range(R)]

            policy = (pol.TailPolicy(P, n, 1.25, 1.25) if a.schedule == "tail" else
                      pol.SortedPolicy(P, n, 4) if a.schedule == "sorted" else None)
            for s in range(1, hi + 1):
                recs, relaunched = [], [0]
                pos0 = src.pos
                if policy is None:
                    spec = pol.RoundSpec("sync", src.take(P, s), n)
                    Lt, _ = lengths_for(spec, s, 0)
                    order = sync_dispatch_order(P, n, np.random.default_rng([a.seed, s, 0]))
                    _, rec = rep.run_round(spec, lambda p, j: Lt[p][j], order, f"p{s}")
                    recs.append(rec)
                    accepted = rec["tokens"]
                else:
                    counter = {"r": 0}

                    def run_round(spec, s=s):
                        counter["r"] += 1
                        Lt, rl = lengths_for(spec, s, counter["r"])
                        relaunched[0] += rl
                        rr, rec = rep.run_round(spec, lambda p, j: Lt[p][j], order_for(spec, s, counter["r"]),
                                                f"p{s}r{counter['r']}")
                        rec["relaunched_prompts"] = rl
                        recs.append(rec)
                        return rr

                    res = pol.collect_step(policy, src, s, P, 0, run_round)
                    accepted = int(sum(rr.tokens[q] for rr, _, grp in res.kept for q in grp))
                out["steps"][s] = dict(rounds=recs, gen_s=sum(x["wall_s"] for x in recs),
                                       attempted=int(sum(x["tokens"] for x in recs)), accepted=accepted,
                                       fresh_prompts=src.pos - pos0, relaunched_prompts=relaunched[0],
                                       pending=(policy.pending() if policy else 0), engine_stats=E.reset())
                write()
        out["total_s"] = time.time() - t_start
        write()
    finally:
        if E is not None:
            E.stop()
    print(json.dumps(dict(done=a.out, steps=sorted(out["steps"]), total_s=out.get("total_s"))))


if __name__ == "__main__":
    main()
