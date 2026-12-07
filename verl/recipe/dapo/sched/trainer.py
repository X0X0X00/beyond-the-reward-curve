# Copyright 2026 the authors of "Beyond the Reward Curve"
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""RayDAPOTrainer with the Tail (RollPacker tail batching) or Sorted (SortedRL on-policy) rollout scheduler.

Only the way a step's batch is *collected* changes; from `self.checkpoint_manager.sleep_replicas()` on, fit() is a
verbatim copy of RayDAPOTrainer.fit (recipe/dapo/dapo_ray_trainer.py), so GRPO (filter off), PPO (critic + GAE) and
DAPO (filter on) train exactly as in sync.

Collection (policies.collect_step): rounds of single-response vLLM requests, each prompt's responses submitted
together, prompts in a seeded random order; results are fed to a RoundTracker as they come back; the tracker decides
which requests to abort. The step's batch is the first P complete groups that pass the filter, each group = n finished
responses of one launch of one prompt, all generated with the current weights (asserted below).

Config (hydra, set by scripts/run_0.6b.sh):
  +scheduler.mode=tail|sorted
  +scheduler.tail.eta_prompts=1.25  +scheduler.tail.eta_responses=1.25   (RollPacker default)
  +scheduler.sorted.group_batches=4                                       (SortedRL default)
  actor_rollout_ref.rollout.agent.agent_loop_config_path=<this dir>/agent_loops.yaml
  actor_rollout_ref.rollout.agent.default_agent_loop=sched_single_turn
  +actor_rollout_ref.rollout.agent.agent_loop_manager_class=recipe.dapo.sched.manager.SchedAgentLoopManager
"""

import os
import uuid
from collections import defaultdict
from pprint import pprint

import numpy as np
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_throughout_metrics, compute_timing_metrics
from verl.trainer.ppo.ray_trainer import compute_advantage
from verl.trainer.ppo.reward import extract_reward
from verl.utils.checkpoint.checkpoint_manager import should_save_ckpt_esi
from verl.utils.metric import reduce_metrics
from verl.utils.profiler import marked_timer

from ..dapo_ray_trainer import RayDAPOTrainer
from .accounting import SchedStepStats
from .policies import CapHit, PromptItem, RoundTracker, collect_step, keep_all, make_policy, std_filter


def _resp_prompt_len(row: DataProto):
    resp_len = row.batch["responses"].shape[-1]
    am = row.batch["attention_mask"]
    return int(am[0, -resp_len:].sum()), int(am[0, :-resp_len].sum())


def concat_rows(rows: list) -> DataProto:
    """DataProto.concat of single-row outputs whose non-tensor keys may differ (e.g. an extra field missing)."""
    keys = set().union(*[r.non_tensor_batch.keys() for r in rows])
    for r in rows:
        for k in keys - r.non_tensor_batch.keys():
            arr = np.empty(len(r), dtype=object)
            arr[:] = None
            r.non_tensor_batch[k] = arr
    return DataProto.concat(rows)


class PromptSource:
    """Single prompts from the trainer's dataloader, across epochs. Rows drawn from a batch but not used yet stay
    buffered; buffer, key counter and dataloader position go into the checkpoint (scheduler.pt)."""

    def __init__(self, dataloader):
        self.dl, self._it, self.rows, self.next_key, self.batches = dataloader, None, [], 0, 0

    def _pull(self):
        if self._it is None:
            self._it = iter(self.dl)
        try:
            batch_dict = next(self._it)
        except StopIteration:
            self._it = iter(self.dl)
            batch_dict = next(self._it)
        self.batches += 1
        dp = DataProto.from_single_dict(batch_dict)
        self.rows.extend(dp.select_idxs([i]) for i in range(len(dp)))

    def take(self, k: int, step: int) -> list:
        while len(self.rows) < k:
            self._pull()
        out, self.rows = self.rows[:k], self.rows[k:]
        items = []
        for r in out:
            info = r.non_tensor_batch.get("extra_info")
            idx = info[0].get("index", -1) if info is not None and isinstance(info[0], dict) else -1
            items.append(PromptItem(key=self.next_key, row=r, index=int(idx), first_step=step))
            self.next_key += 1
        return items

    def state_dict(self):
        return {"rows": self.rows, "next_key": self.next_key, "batches": self.batches, "dataloader": self.dl.state_dict()}

    def load_state_dict(self, sd):
        self.rows, self.next_key, self.batches = sd["rows"], sd["next_key"], sd["batches"]
        self.dl.load_state_dict(sd["dataloader"])
        self._it = None


class SchedRayDAPOTrainer(RayDAPOTrainer):
    def init_workers(self):
        from verl.workers.rollout.replica import RolloutReplicaRegistry

        from .vllm_server import SchedvLLMReplica

        sched = self.config.get("scheduler", None)
        self.sched_mode = sched.get("mode") if sched is not None else None
        assert self.sched_mode in ("tail", "sorted"), f"scheduler.mode must be tail|sorted, got {self.sched_mode!r}"
        assert not self.config.algorithm.use_kl_in_reward, "Tail/Sorted ports: KL in reward not supported"
        RolloutReplicaRegistry.register("vllm", lambda: SchedvLLMReplica)
        super().init_workers()
        from .manager import SchedAgentLoopManager

        assert isinstance(self.async_rollout_manager, SchedAgentLoopManager), (
            "set +actor_rollout_ref.rollout.agent.agent_loop_manager_class=recipe.dapo.sched.manager.SchedAgentLoopManager"
        )
        self.async_rollout_manager.set_sched_servers(
            [s for r in self.llm_server_manager.get_replicas() for s in r.servers]
        )
        P, n = self.config.data.train_batch_size, self.config.actor_rollout_ref.rollout.n
        self.sched_policy = make_policy(self.sched_mode, P, n, sched.get(self.sched_mode, None))
        self.sched_source = PromptSource(self.train_dataloader)
        self.sched_seed = int(self.config.data.get("seed", 1) or 1)
        self.sched_run_id = uuid.uuid4().hex[:8]
        print(f"[sched] mode={self.sched_mode} policy={type(self.sched_policy).__name__} {vars(self.sched_policy).get('P_spec', '')}")

    # -- checkpoint: the deferred-prompt queue / buffer and the prompt source are part of the training state -----------
    def _sched_ckpt_path(self):
        return os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}", "scheduler.pt")

    def _save_checkpoint(self):
        # scheduler.pt goes in first (atomically): verl writes latest_checkpointed_iteration.txt last, so a checkpoint
        # that the tracker file points to always has its scheduler state, even if the process dies mid-save
        path = self._sched_ckpt_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"policy": self.sched_policy.state_dict(), "source": self.sched_source.state_dict()}, path + ".tmp")
        os.replace(path + ".tmp", path)
        super()._save_checkpoint()

    def _load_checkpoint(self):
        out = super()._load_checkpoint()
        if self.global_steps > 0:
            path = self._sched_ckpt_path()
            assert os.path.exists(path), f"resuming a {self.sched_mode} run needs {path}"
            sd = torch.load(path, weights_only=False)
            self.sched_policy.load_state_dict(sd["policy"])
            self.sched_source.load_state_dict(sd["source"])  # also restores the dataloader position
            print(f"[sched] restored scheduler state: {self.sched_policy.pending()} pending prompts")
        return out

    # -- one round --------------------------------------------------------------------------------------------------
    def _sched_round(self, spec, step: int, stats: SchedStepStats, keep_fn, metric_name: str, agent_metrics: list):
        n = self.config.actor_rollout_ref.rollout.n
        round_idx = len(stats.rounds) + 1
        pb = DataProto.concat([it.row for it in spec.prompts])
        pb.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in spec.prompts], dtype=object)
        req = pb.repeat(repeat_times=spec.n_launch, interleave=True)  # request i -> prompt i // n_launch
        gen = self._get_gen_batch(req)  # req keeps data_source / reward_model / extra_info / uid
        rids = [f"sched-{self.sched_run_id}-{step}-{round_idx}-{i}" for i in range(len(req))]
        rng = np.random.default_rng([self.sched_seed, step, round_idx])
        order = [int(p) * spec.n_launch + j for p in rng.permutation(len(spec.prompts)) for j in range(spec.n_launch)]
        tracker = RoundTracker(spec, n, keep_fn)
        outs, prompt_tokens = {}, {}
        t_gen_end = np.full(len(req), np.nan)  # wall clock when the agent loop got the request back from vLLM

        def on_result(i, out: DataProto):
            agent_metrics.extend(out.meta_info.pop("metrics", None) or [])
            tokens, plen = _resp_prompt_len(out)
            prompt_tokens[i] = plen
            finished = out.non_tensor_batch["sched_stop_reason"][0] != "aborted"
            if "sched_t_end" in out.non_tensor_batch:
                t_gen_end[i] = float(out.non_tensor_batch["sched_t_end"][0])
            value = None
            if finished:
                outs[i] = out
                value = float(out.non_tensor_batch[metric_name][0]) if metric_name in out.non_tensor_batch else None
            aborts, stop = tracker.on_result(i, tokens, finished, value)
            return [rids[j] for j in aborts], stop

        timing = self.async_rollout_manager.stream_round(gen, rids, order, on_result)
        if "t0" in timing:
            timing["t_gen_end"] = t_gen_end - timing["t0"]
        rr = tracker.finalize()
        rr.payload = {"req": req, "outs": outs, "step": step}
        stats.record_round(step, rr, prompt_tokens, timing)  # queue_after: set_queue_after, after end_round
        return rr

    def _sched_build_batch(self, step_res, step: int) -> DataProto:
        n = self.config.actor_rollout_ref.rollout.n
        parts = []
        for rr, _, grp in step_res.kept:
            assert rr.payload["step"] == step, "latest-policy check: a group from an earlier step reached training"
            assert len(grp) == n
            parts.append(rr.payload["req"].select_idxs(grp).union(concat_rows([rr.payload["outs"][q] for q in grp])))
        batch = concat_rows(parts)
        # sync sets this on new_batch before generation (RayDAPOTrainer.fit); the actor's log-prob pass reads it
        batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        uids, counts = np.unique(batch.non_tensor_batch["uid"], return_counts=True)
        assert len(uids) == self.config.data.train_batch_size and (counts == n).all(), "complete-group check failed"
        assert (batch.non_tensor_batch["sched_stop_reason"] == "completed").all()
        return batch

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self.gen_steps = 0
        self.max_steps_duration = 0

        # load checkpoint before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        self.gen_steps += 1
        last_val_metrics = None

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        timing_raw = defaultdict(float)
        P, n = self.config.data.train_batch_size, self.config.actor_rollout_ref.rollout.n
        filter_cfg = self.config.algorithm.filter_groups
        keep_fn = std_filter if filter_cfg.enable else keep_all
        metric_name = filter_cfg.metric if filter_cfg.enable else "acc"
        cap = filter_cfg.max_num_gen_batches if filter_cfg.enable else 0
        stats = SchedStepStats(n, self.config.data.max_response_length, self.sched_mode, P)

        while True:
            if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
            metrics = {}

            with marked_timer("start_profile", timing_raw):
                self._start_profiling(
                    not prev_step_profile and curr_step_profile
                    if self.config.global_profiler.profile_continuous_steps
                    else curr_step_profile
                )

            is_last_step = self.global_steps >= self.total_training_steps

            with marked_timer("step", timing_raw):
                # === collect: Tail / Sorted rounds until P complete groups pass the filter ===
                agent_metrics = []
                with marked_timer("gen", timing_raw, "red"):
                    try:
                        step_res = collect_step(
                            self.sched_policy,
                            self.sched_source,
                            self.global_steps,
                            P,
                            cap,
                            lambda spec: self._sched_round(
                                spec, self.global_steps, stats, keep_fn, metric_name, agent_metrics
                            ),
                            after_round=lambda rr: stats.set_queue_after(self.sched_policy.pending()),
                        )
                    except CapHit as e:
                        stats.dump(self.global_steps, "cap_hit")
                        raise ValueError(str(e) + " Please check if your data are too difficult.") from e
                for k, v in self._sched_agent_timing(agent_metrics).items():
                    timing_raw[k] = v
                with marked_timer("reward", timing_raw, "yellow"):
                    batch = self._sched_build_batch(step_res, self.global_steps)
                    reward_tensor, reward_extra_infos_dict = extract_reward(batch)
                    batch.batch["token_level_scores"] = reward_tensor
                    if reward_extra_infos_dict:
                        batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
                    batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
                surplus_tokens = sum(rr.tokens[q] for rr, _, grp in step_res.surplus for q in grp)

                # ===== verbatim from RayDAPOTrainer.fit from here on =====
                self.checkpoint_manager.sleep_replicas()

                # === Updating ===
                # Balance the number of valid tokens across DP ranks.
                # NOTE: This usually changes the order of data in the `batch`,
                # which won't affect the advantage calculation (since it's based on uid),
                # but might affect the loss calculation (due to the change of mini-batching).
                # TODO: Decouple the DP balancing and mini-batching.
                if self.config.trainer.balance_batch:
                    self._balance_batch(batch, metrics=metrics)

                # compute global_valid tokens
                batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                if not self.config.algorithm.use_kl_in_reward:
                    batch = self.compute_kl_related_metrics(batch, metrics, timing_raw)

                # compute values
                if self.use_critic:
                    with marked_timer("values", timing_raw, "cyan"):
                        values = self._compute_values(batch)
                        batch = batch.union(values)

                # Compute rollout correction weights and off-policy metrics (inherited from RayPPOTrainer)
                from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                if rollout_corr_config is not None and "rollout_log_probs" in batch.batch:
                    batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                    # IS and off-policy metrics already have rollout_corr/ prefix
                    metrics.update(is_metrics)
                    # add diff of probs too.
                    from verl.utils.debug.metrics import calculate_debug_metrics

                    metrics.update(calculate_debug_metrics(batch))

                with marked_timer("adv", timing_raw, "brown"):
                    # compute advantages, executed on the driver process
                    norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                    batch = compute_advantage(
                        batch,
                        adv_estimator=self.config.algorithm.adv_estimator,
                        gamma=self.config.algorithm.gamma,
                        lam=self.config.algorithm.lam,
                        num_repeat=self.config.actor_rollout_ref.rollout.n,
                        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                        config=self.config.algorithm,
                    )

                # update critic
                if self.use_critic:
                    with marked_timer("update_critic", timing_raw, "pink"):
                        critic_output = self._update_critic(batch)
                    critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                    metrics.update(critic_output_metrics)

                # implement critic warmup
                if self.config.trainer.critic_warmup <= self.global_steps:
                    # update actor
                    with marked_timer("update_actor", timing_raw, "red"):
                        actor_output = self._update_actor(batch)

                    # Check if ESI/training plan is close to expiration
                    esi_close_to_expiration = should_save_ckpt_esi(
                        max_steps_duration=self.max_steps_duration,
                        redundant_time=self.config.trainer.esi_redundant_time,
                    )
                    if self.config.trainer.save_freq > 0 and (
                        is_last_step
                        or self.global_steps % self.config.trainer.save_freq == 0
                        or esi_close_to_expiration
                    ):
                        if esi_close_to_expiration:
                            print("Force saving checkpoint: ESI instance expiration approaching.")
                        with marked_timer("save_checkpoint", timing_raw, "green"):
                            self._save_checkpoint()

                    with marked_timer("update_weights", timing_raw, "red"):
                        self.checkpoint_manager.update_weights()
                    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                    metrics.update(actor_output_metrics)

                # Log rollout generations if enabled
                rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                if rollout_data_dir:
                    dump_extras = {
                        k: batch.non_tensor_batch[k]
                        for k in (reward_extra_infos_dict or {})
                        if k in batch.non_tensor_batch
                    }
                    if "score" in dump_extras:  # keep the base 'score' column = total reward incl. overlong penalty
                        dump_extras["math_score"] = dump_extras.pop("score")
                    dump_extras["uid"] = batch.non_tensor_batch["uid"]
                    self._log_rollout_data(batch, dump_extras, timing_raw, rollout_data_dir)

            # validate
            if self.config.trainer.test_freq > 0 and (
                is_last_step or self.global_steps % self.config.trainer.test_freq == 0
            ):
                with marked_timer("testing", timing_raw, "green"):
                    val_metrics: dict = self._validate()
                    if is_last_step:
                        last_val_metrics = val_metrics
                metrics.update(val_metrics)

            with marked_timer("stop_profile", timing_raw):
                next_step_profile = (
                    self.global_steps + 1 in self.config.global_profiler.steps
                    if self.config.global_profiler.steps is not None
                    else False
                )
                self._stop_profiling(
                    curr_step_profile and not next_step_profile
                    if self.config.global_profiler.profile_continuous_steps
                    else curr_step_profile
                )
                prev_step_profile = curr_step_profile
                curr_step_profile = next_step_profile

            steps_duration = timing_raw.get("step", 0)
            self.max_steps_duration = max(self.max_steps_duration, steps_duration)

            # collect metrics
            metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
            metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
            # TODO: implement actual tflpo and theoretical tflpo
            n_gpus = self.resource_pool_manager.get_n_gpus()
            metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
            timing_raw = defaultdict(float)  # clear timing
            # ===== end of the verbatim part =====

            metrics["train/num_gen_batches"] = len(step_res.rounds)
            metrics.update(
                stats.finalize(
                    batch, surplus_tokens, len(step_res.surplus), self.global_steps, self.sched_policy.pending()
                )
            )
            stats.reset()
            batch = None

            # TODO: make a canonical logger that supports various backend
            logger.log(data=metrics, step=self.global_steps)

            if is_last_step:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                pprint(f"Final validation metrics: {last_val_metrics}")
                print(f"[sched] {self.sched_policy.pending()} prompts still pending at the end (deferred, never trained)")
                progress_bar.close()
                return

            progress_bar.update(1)
            self.global_steps += 1
            self.gen_steps += 1

    @staticmethod
    def _sched_agent_timing(agent_metrics: list) -> dict:
        """agent_loop/* timings over every request of the step (verl logs them per generate_sequences call)."""
        if not agent_metrics:
            return {}
        out = {}
        for key in ("generate_sequences", "compute_score", "num_preempted"):
            vals = np.array([m.get(key, 0) or 0 for m in agent_metrics], dtype=float)
            out[f"agent_loop/{key}/min"] = float(vals.min())
            out[f"agent_loop/{key}/max"] = float(vals.max())
            out[f"agent_loop/{key}/mean"] = float(vals.mean())
        return out
