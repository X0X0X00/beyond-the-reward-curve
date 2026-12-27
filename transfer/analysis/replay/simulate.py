"""Predict a policy replay on the CPU: replay.py itself, with the vLLM engines replaced by a virtual-clock model.

    python simulate.py --tau T0,TB,TC --round-s C [--abort-s D] -- <the replay.py arguments>

Everything that defines the workload (pool order, relaunch draws, dispatch order, routing, policies, stop rule) is
replay.py's own code and random streams, so a simulated run and a GPU run with the same arguments serve the same
requests. Only time is modelled: each engine runs up to 256 requests first come first served, every decode step gives
each running request one token, and a step with b running requests that hold c context tokens (prompt plus response so
far) takes T0 + TB * b + TC * c seconds. Each round adds C seconds (submission, first prefill, return). Aborted requests
come back D seconds after the stop. fit_simulator.py estimates the constants from recorded engine counters.
"""
import argparse, heapq, sys, time as real_time, types
from collections import deque

import replay


class Clock:
    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now


class SimEngines:
    slots = 256

    def __init__(self, gpus, eargs, env, seed, startup_timeout=0, fake=False):
        import random
        m = len(gpus)
        self.procs = [None] * m
        self.info = [dict(engine=k, simulated=True) for k in range(m)]
        self.rng, self.inflight, self.where = random.Random(seed), [0] * m, {}
        self.wait = [deque() for _ in range(m)]
        self.heap = [[] for _ in range(m)]          # (step at which the request finishes, request id)
        self.run = [{} for _ in range(m)]           # request id -> (step at admission, forced length, prompt tokens)
        self.steps = [0.0] * m
        self.ctx = [0.0] * m                        # context tokens held by the running requests
        self.out = deque()
        self.stats = [self.zero() for _ in range(m)]

    @staticmethod
    def zero():
        return dict(iters=0.0, running_sum=0.0, gen_tokens=0.0, ctx_sum=0.0, busy_s=0.0, preempted=0, kv_max=0.0)

    route, returned = replay.Engines.route, replay.Engines.returned

    def tau(self, k):
        return T0 + TB * len(self.run[k]) + TC * self.ctx[k]

    def leave(self, k, rid):
        s0, L, p = self.run[k].pop(rid)
        self.ctx[k] -= p + self.steps[k] - s0
        return s0, L

    def admit(self, k):
        while self.wait[k] and len(self.run[k]) < self.slots:
            rid, L, p = self.wait[k].popleft()
            self.run[k][rid] = (self.steps[k], L, p)
            self.ctx[k] += p
            heapq.heappush(self.heap[k], (self.steps[k] + L, rid))

    def submit(self, reqs):
        CLOCK.now += ROUND_S
        for rid, ids, L in reqs:
            self.wait[self.route(rid)].append((rid, L, len(ids)))
        for k in range(len(self.run)):
            self.admit(k)

    def advance(self, dt):
        for k in range(len(self.run)):
            b = len(self.run[k])
            if b:
                d = dt / self.tau(k)
                s = self.stats[k]
                s["iters"] += d; s["running_sum"] += d * b; s["gen_tokens"] += d * b; s["busy_s"] += dt
                s["ctx_sum"] += d * (self.ctx[k] + 0.5 * d * b)
                self.steps[k] += d; self.ctx[k] += d * b
        CLOCK.now += dt

    def get(self, deadline=None):
        if self.out:
            return self.out.popleft()
        best = None
        for k in range(len(self.run)):
            h = self.heap[k]
            while h and h[0][1] not in self.run[k]:
                heapq.heappop(h)
            if h:
                dt = max(0.0, h[0][0] - self.steps[k]) * self.tau(k)
                if best is None or dt < best[0]:
                    best = (dt, k)
        assert best is not None, "no request in flight"
        self.advance(best[0])
        k = best[1]
        _, rid = heapq.heappop(self.heap[k])
        _, L = self.leave(k, rid)
        self.admit(k)
        return "done", (k, rid, L, True, 0.0, CLOCK.now, 0)

    def abort(self, rids):
        rids = [r for r in rids if r in self.where]
        full = len(rids) >= sum(self.inflight)  # the round has stopped: its last requests drain
        if full:
            CLOCK.now += ABORT_S
        for rid in rids:
            k = self.where[rid]
            if rid in self.run[k]:
                s0, L = self.leave(k, rid)
                n = min(L, int(self.steps[k] - s0))
            else:
                n = 0
                self.wait[k] = deque(x for x in self.wait[k] if x[0] != rid)
            self.out.append(("done", (k, rid, n, False, 0.0, CLOCK.now, 0)))
        for k in range(len(self.run)):
            self.admit(k)

    def reset(self):
        st = [dict(s, engine=k) for k, s in enumerate(self.stats)]
        self.stats = [self.zero() for _ in self.stats]
        return st

    def stop(self):
        pass


if __name__ == "__main__":
    i = sys.argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", required=True)
    ap.add_argument("--round-s", type=float, required=True)
    ap.add_argument("--abort-s", type=float, default=0.1)
    a = ap.parse_args(sys.argv[1:i])
    T0, TB, TC = map(float, a.tau.split(","))
    ROUND_S, ABORT_S, CLOCK = a.round_s, a.abort_s, Clock()
    replay.Engines = SimEngines
    replay.time = types.SimpleNamespace(time=CLOCK.time, sleep=real_time.sleep)
    sys.argv = ["replay.py", "--fake-engine"] + sys.argv[i + 1:]
    replay.main()
