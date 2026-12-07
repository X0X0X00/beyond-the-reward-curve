# Copyright 2026 the authors of "Beyond the Reward Curve"
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""vLLM server / replica for the Tail and Sorted schedulers: abort single requests by the request id we chose.

verl's vLLMHttpServer.abort_request() looks requests up by vLLM's *internal* id (external id + random suffix), so it
cannot find ours; AsyncLLM.abort(ids) with external ids can. sched_abort() calls it, remembers the ids (a request that
reaches generate() after its abort returns at once with stop_reason "aborted" and no tokens) and repeats the abort a
few times shortly after, for a request that was between admission and engine registration when the first abort ran.
An aborted request comes back from generate() with the tokens it had decoded (vLLM's final output is cumulative) and
stop_reason "aborted"; the trainer counts those tokens as attempted and never reuses them.

Used only when SchedRayDAPOTrainer registers SchedvLLMReplica for "vllm"; sync runs keep the stock classes.
"""

import asyncio
import logging

import ray

from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer, vLLMReplica

logger = logging.getLogger(__file__)

# one Tail short round of p256 x n16 is 320 x 20 = 6400 requests; Sorted launches up to 4P x n at once
SCHED_MAX_CONCURRENCY = 32768
_REABORT_DELAYS_S = (0.05, 0.5, 2.0)


class SchedvLLMHttpServer(vLLMHttpServer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sched_cancelled: set[str] = set()

    async def generate(self, prompt_ids, sampling_params, request_id, *args, **kwargs) -> TokenOutput:
        if request_id in self._sched_cancelled:
            return TokenOutput(token_ids=[], stop_reason="aborted", extra_fields={"global_steps": self.global_steps})
        return await super().generate(prompt_ids, sampling_params, request_id, *args, **kwargs)

    async def sched_abort(self, request_ids: list[str]) -> int:
        """Abort these requests (external ids); unknown or finished ids are a no-op in vLLM."""
        if self.node_rank != 0 or not request_ids:
            return 0
        ids = list(request_ids)
        self._sched_cancelled.update(ids)
        await self.engine.abort(ids)
        asyncio.get_running_loop().create_task(self._sched_reabort(ids))
        return len(ids)

    async def _sched_reabort(self, ids: list[str]):
        for delay in _REABORT_DELAYS_S:
            await asyncio.sleep(delay)
            live = [i for i in ids if i in self.engine.output_processor.external_req_ids]
            if live:
                logger.warning(f"re-aborting {len(live)} request(s) that registered after their abort")
                try:
                    await self.engine.abort(live)
                except Exception:  # engine asleep / shutting down: nothing left to abort
                    logger.exception("re-abort failed")

    async def sched_reset(self):
        """Forget the ids of finished rounds (request ids are unique per round, this only bounds memory)."""
        self._sched_cancelled.clear()

    async def sched_inflight(self) -> int:
        return len(self.engine.output_processor.request_states) if self.node_rank == 0 else 0


class SchedvLLMReplica(vLLMReplica):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(SchedvLLMHttpServer)

    @property
    def max_concurrency(self) -> int:
        return max(super().max_concurrency, SCHED_MAX_CONCURRENCY)
