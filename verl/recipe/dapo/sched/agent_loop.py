# Copyright 2026 the authors of "Beyond the Reward Curve"
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Single-turn agent loop for the Tail and Sorted schedulers.

Same generation as verl's SingleTurnAgentLoop (it calls it), with two additions:
  * the vLLM request id is the one the trainer chose (batch column `sched_rid`, e.g. "sched-<run>-<step>-<round>-<i>"),
    so the trainer can abort single responses through SchedvLLMHttpServer.sched_abort();
  * per-trajectory extra fields: sched_rid, sched_stop_reason ("completed" | "aborted"), sched_gen_tokens (tokens
    decoded, also for an aborted request), sched_t_start / sched_t_end (wall clock, s);
  * an aborted response is never trained on or used by the filter, so it is not sent to the reward function
    (reward_score 0, no reward_extra_info): the streaming reward call (detokenize + math_verify + a Ray round trip)
    would otherwise be overhead that only Tail/Sorted pay.
Rows without `sched_rid` (validation) behave exactly like single_turn_agent.

Registered through actor_rollout_ref.rollout.agent.agent_loop_config_path = recipe/dapo/sched/agent_loops.yaml and
default_agent_loop = sched_single_turn (set by scripts/run_0.6b.sh for tail/sorted runs only).
"""

import time
from typing import Any

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.workers.rollout.llm_server import LLMServerClient

SCHED_RID_PREFIX = "sched-"

# LLMServerClient replaces every request id with a fresh uuid before it reaches vLLM (unless full_determinism, which
# also changes vLLM's batching). Pass ours through. This module is imported only by tail/sorted runs.
_stock_vllm_request_id = LLMServerClient._vllm_request_id


def _vllm_request_id(self, request_id: str) -> str:
    if isinstance(request_id, str) and request_id.startswith(SCHED_RID_PREFIX):
        return request_id
    return _stock_vllm_request_id(self, request_id)


LLMServerClient._vllm_request_id = _vllm_request_id


class _RequestIdClient:
    """Wraps the agent loop's LLM client for one trajectory: forces our request id, keeps the raw TokenOutput."""

    def __init__(self, client, request_id):
        self._client, self._request_id, self.last = client, request_id, None

    def __getattr__(self, name):
        return getattr(self._client, name)

    async def generate(self, request_id, **kwargs):
        self.last = await self._client.generate(request_id=self._request_id or request_id, **kwargs)
        return self.last


class SchedSingleTurnAgentLoop(SingleTurnAgentLoop):
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        rid = kwargs.get("sched_rid")
        rid = str(rid) if rid is not None else None
        client = _RequestIdClient(self.server_manager, rid)
        self.server_manager = client
        t_start = time.time()
        try:
            output = await super().run(sampling_params, **kwargs)
        finally:
            self.server_manager = client._client
        raw = client.last
        stop_reason = (raw.stop_reason if raw is not None else None) or "completed"
        if rid is not None and stop_reason == "aborted" and output.reward_score is None:
            # AgentLoopWorker._compute_score skips outputs whose reward_score is already set
            output.reward_score = 0.0
            output.extra_fields["reward_extra_info"] = {}
        output.extra_fields.setdefault("num_cached_tokens", None)
        output.extra_fields.update(
            {
                "sched_rid": rid,
                "sched_stop_reason": "aborted" if stop_reason == "aborted" else "completed",
                "sched_gen_tokens": len(raw.token_ids) if raw is not None else 0,
                "sched_t_start": t_start,
                "sched_t_end": time.time(),
            }
        )
        return output
