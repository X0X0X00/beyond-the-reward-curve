# Copyright 2026 the authors of "Beyond the Reward Curve"
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Agent loop manager for the Tail and Sorted schedulers: one request per response, results as they finish.

verl's AgentLoopManager.generate_sequences splits a batch over the agent loop workers and returns when every
trajectory is done (asyncio.gather). stream_round() instead sends every row (= one response) as its own call to a
worker, hands each result to a callback the moment it is back, and aborts the requests the callback names
(SchedvLLMHttpServer.sched_abort). Tokenisation, generation, streaming reward and padding are verl's own worker code.
Validation still goes through the inherited generate_sequences.

Results are handed to the callback strictly in the order they reach this event loop (a done-callback per request
feeds a FIFO queue), so arrival order decides which n responses form a group and which groups are the first P.
"""

import asyncio
import time

import numpy as np
import ray

from verl.experimental.agent_loop.agent_loop import AgentLoopManager, AgentLoopWorker
from verl.protocol import DataProto
from verl.utils.ray_utils import auto_await

from .vllm_server import SCHED_MAX_CONCURRENCY


class SchedAgentLoopManager(AgentLoopManager):
    def __init__(self, *args, **kwargs):
        # a round can have thousands of single-row calls in flight per worker
        self.agent_loop_workers_class = ray.remote(max_concurrency=SCHED_MAX_CONCURRENCY)(AgentLoopWorker)
        super().__init__(*args, **kwargs)
        self.sched_servers = []

    def set_sched_servers(self, servers):
        self.sched_servers = list(servers)

    async def _sched_abort(self, rids):
        if rids:
            await asyncio.gather(*[s.sched_abort.remote(rids) for s in self.sched_servers])

    @auto_await
    async def stream_round(self, gen_batch: DataProto, rids: list, order: list, on_result) -> dict:
        """Submit row i of gen_batch as request rids[i], rows in the given order (round-robin over the workers).
        on_result(i, single_row_output) -> (request ids to abort, stop) is called for every row as it comes back,
        finished or aborted. Returns when every request is back (aborted ones return quickly)."""
        assert self.sched_servers, "set_sched_servers() first"
        await asyncio.gather(*[s.sched_reset.remote() for s in self.sched_servers])
        workers = self.agent_loop_workers
        t0 = time.time()
        t_submit, t_return = np.zeros(len(rids)), np.zeros(len(rids))
        seq = np.full(len(rids), -1, dtype=np.int64)  # position in the order results were handed to on_result
        arrivals = asyncio.Queue()  # (row, future, arrival time): FIFO = order the results reached this loop
        futs = []  # keep the futures referenced until the round is over

        def arrived(fut, i):
            arrivals.put_nowait((i, fut, time.time() - t0))

        for j, i in enumerate(order):
            row = gen_batch.select_idxs([i])
            row.non_tensor_batch["sched_rid"] = np.array([rids[i]], dtype=object)
            ref = workers[j % len(workers)].generate_sequences.remote(row)
            futs.append(asyncio.wrap_future(ref.future()))
            futs[-1].add_done_callback(lambda fut, i=i: arrived(fut, i))
            t_submit[i] = time.time() - t0
        t_submitted = time.time() - t0
        n_back, t_stop = 0, None
        while n_back < len(order):
            batch = [await arrivals.get()]
            while not arrivals.empty():  # everything that came back meanwhile, still in arrival order
                batch.append(arrivals.get_nowait())
            to_abort = []
            for i, fut, t_ret in batch:
                t_return[i], seq[i] = t_ret, n_back
                n_back += 1
                aborts, stop = on_result(i, fut.result())
                to_abort.extend(aborts)
                if stop and t_stop is None:
                    t_stop = time.time() - t0
            await self._sched_abort(to_abort)
        return {
            "t_submit": t_submit,
            "t_return": t_return,
            "seq": seq,
            "t0": t0,
            "submitted_s": t_submitted,
            "stop_s": t_stop,
            "end_s": time.time() - t0,
        }
