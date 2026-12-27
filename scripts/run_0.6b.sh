#!/usr/bin/env bash
# Run ONE RL run (GRPO / PPO / DAPO x Sync / Tail / Sorted) on Qwen3-0.6B-Base, by name, on the GPU(s) in
# CUDA_VISIBLE_DEVICES. Minimal standalone launcher; it composes the same training configuration as the launcher used
# for our runs (apart from paths and logging: wandb is off unless WANDB=1).
#
#   CUDA_VISIBLE_DEVICES=0 scripts/run_0.6b.sh 0.6b-dapo-sync-s1
#   DRY_RUN=1 scripts/run_0.6b.sh 0.6b-ppo-tail-n16    # print the composed hydra config only: no training, no outputs
#   CUDA_VISIBLE_DEVICES=0 scripts/run_0.6b.sh 0.6b-grpo-sync-s1 key=value ...   # extra hydra overrides go last, win
#   scripts/run_batch.sh ...                           # several runs: one after another, or one worker per GPU
#
# Run name: <size>-<algo>-<sched>-<variant>
#   size     0.6b            (the model is $MODELS_DIR/Qwen3-0.6B-Base unless MODEL is set; other sizes below)
#   algo     grpo | ppo | dapo
#   sched    sync   = stock trainer of verl's DAPO recipe (recipe.dapo.main_dapo)
#            tail   = RollPacker-style tail batching    } verl/recipe/dapo/sched/ (recipe.dapo.sched.main_sched)
#            sorted = SortedRL on-policy                 }
#   variant  s1|s2|s3      core config, seed 1/2/3: 128 prompts x 8 responses, 2K response limit, 100 steps,
#                          validation + checkpoint at steps 50/100, MATH-500 on the final model
#            len1k|len4k   response limit 1K / 4K        } 50 steps, seed 1,
#            n4|n16        responses per prompt 4 / 16   } validation + checkpoint at step 50,
#            p64|p256      prompts per step 64 / 256     } everything else as the core config
#
# Outputs: $OUT_BASE/<GRPO|PPO|DAPO>/<run>/  train.<attempt>.log (train.log = latest), metrics.<attempt>.jsonl (every
#   logged metric, one line per step), token_accounting.jsonl, sched_ledger.jsonl (tail/sorted), ckpt/, rollouts/,
#   val_generations/, tensorboard/, wandb/ (WANDB=1), meta/ (hydra overrides of each attempt, commit),
#   eval_math500/ (core runs), DONE when finished, CAPHIT when DAPO hit the resampling cap.
# Launching the same name again resumes from the latest checkpoint (trainer.resume_mode=auto). Checkpoints exist only
# at steps 50 and 100, so a run stopped before step 50 starts again from step 0. A run with DONE is skipped (move its
# directory away to run it again).
# Exit code: 0 = done; 75 = DAPO hit the resampling cap (algorithm.filter_groups.max_num_gen_batches): recorded as a
#   failed run (marker CAPHIT in the run directory) and not retried; 2 = bad run name or missing model/data file and
#   4 = resume refused (see the message): fix and launch again; anything else = failure (launch again to resume).
# PRINT_RUN_DIR=1 only prints the run's output directory and exits (scripts/run_batch.sh uses it).
#
# Other model sizes: the run name's size picks $MODELS_DIR/Qwen3-<size>-Base (or set MODEL); everything else stays the
# same:
#   1.7B  CUDA_VISIBLE_DEVICES=0 scripts/run_0.6b.sh 1.7b-dapo-sync-s1             (one A100 40GB, same layout as 0.6B)
#   4B    two GPUs per run, and AdamW without foreach (with foreach the 4B actor does not fit in 40 GB per GPU):
#           CUDA_VISIBLE_DEVICES=0,1 scripts/run_0.6b.sh 4b-grpo-sync-s1 \
#             'actor_rollout_ref.actor.optim.override_optimizer_config={foreach:false}'
#         PPO additionally: 'critic.optim.override_optimizer_config={foreach:false}' (the critic has its own optimizer).
#         trainer.n_gpus_per_node follows CUDA_VISIBLE_DEVICES; FSDP2 with param/optimizer offload and vLLM TP=1 are
#         the same as for 0.6B.
#   8B    not part of this study (untested)
set -euo pipefail
# Keep the scheduler-selected NVIDIA mapping on this A100-only Slurm job.
if [[ -n "${SLURM_JOB_ID:-}" && -n "${CUDA_VISIBLE_DEVICES:-}" ]] && command -v nvidia-smi >/dev/null; then
  unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
fi
RUN=${1:?usage: scripts/run_0.6b.sh RUN_NAME [extra hydra overrides...]}
shift
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")

# ---------------- machine-specific settings: edit here or override with environment variables ----------------
REPO=${REPO:-$(dirname "$SCRIPT_DIR")}             # this repository
VERL_DIR=${VERL_DIR:-$REPO/verl}                   # verl source, installed editable by env/install_env.sh
PYTHON=${PYTHON:-python}                           # python of the conda env `scaling-rl`
MODELS_DIR=${MODELS_DIR:-$REPO/models}             # Qwen3-<size>-Base downloaded from Hugging Face (README)
DATA_DIR=${DATA_DIR:-$REPO/data/math_rl}           # train/val/math500.parquet from scripts/prepare_math_data.py
OUT_BASE=${OUT_BASE:-$REPO/outputs}                # every run writes to $OUT_BASE/<GRPO|PPO|DAPO>/<run>/
REWARD_FN=${REWARD_FN:-$SCRIPT_DIR/reward_math_verify.py}
# Optional:
#   MODEL=<dir>       base model; default $MODELS_DIR/Qwen3-<size>-Base for the run name's size
#   MODEL_RUN=<dir>   where the <|im_end|>-stop copy of MODEL goes (see below); default <MODEL>_stop-imend
#   RAY_TMPDIR=<dir>  Ray's temp files (default /tmp/ray); keep it short, Ray's socket paths must stay < 107 bytes
#   WANDB=1           also log to wandb (offline unless WANDB_MODE is set; `wandb sync` later); WANDB_PROJECT=scaling-rl

# Relative paths become absolute here (symlinks kept as they are): the checks below run in the caller's directory,
# training runs after `cd $VERL_DIR`, and both must see the same files.
for v in REPO VERL_DIR MODELS_DIR DATA_DIR OUT_BASE REWARD_FN; do printf -v "$v" '%s' "$(realpath -ms -- "${!v}")"; done
case "$PYTHON" in */*) PYTHON=$(realpath -ms -- "$PYTHON") ;; esac   # a bare name is looked up in PATH
if [ -n "${RAY_TMPDIR:-}" ]; then RAY_TMPDIR=$(realpath -ms -- "$RAY_TMPDIR"); fi

# ---------------- shared settings, identical for every run (fixed up front, never tuned on results) ----------------
MAX_NUM_GEN_BATCHES=6    # DAPO: at most 6 generation rounds per step; not enough groups -> exit 75
GEN_BATCH_RATIO=1        # DAPO: data.gen_batch_size = 1 x prompts per step, so each round is one GRPO step's prompts
OVERLONG_FRAC=0.2        # DAPO: overlong buffer = 20% of the response limit (official DAPO: 4K buffer for a 20K limit)
TAIL_ETA_PROMPTS=1.25    # Tail: short rounds launch floor(eta_p*P) prompts x floor(eta_r*n) responses and stop at P
TAIL_ETA_RESPONSES=1.25  #   complete prompts; a long round when >= P prompts are queued (RollPacker, arXiv 2509.21009)
SORTED_GROUP_BATCHES=4   # Sorted: buffer of 4*P prompts, harvest P complete groups per update (SortedRL, arXiv 2603.23414)

# ---------------- parse the run name ----------------
RESP=2048; N=8; P=128; STEPS=100; SEED=1; TEST_FREQ=50; SAVE_FREQ=50; CORE=0
IFS=- read -r SIZE ALGO KIND VARIANT <<< "$RUN"
case "$SIZE" in 0.6b|1.7b|4b|8b) ;; *) echo "ERROR: unknown model size in $RUN" >&2; exit 2 ;; esac
case "$ALGO" in grpo|ppo|dapo) ;; *) echo "ERROR: unknown algorithm in $RUN" >&2; exit 2 ;; esac
case "$KIND" in sync|tail|sorted) ;; *) echo "ERROR: unknown scheduler in $RUN" >&2; exit 2 ;; esac
case "$VARIANT" in
  s1|s2|s3) SEED=${VARIANT#s}; CORE=1 ;;
  len1k) RESP=1024; STEPS=50 ;;
  len4k) RESP=4096; STEPS=50 ;;
  n4)    N=4;  STEPS=50 ;;
  n16)   N=16; STEPS=50 ;;
  p64)   P=64;  STEPS=50 ;;
  p256)  P=256; STEPS=50 ;;
  *) echo "ERROR: unknown variant in $RUN" >&2; exit 2 ;;
esac

MODEL=$(realpath -ms -- "${MODEL:-$MODELS_DIR/Qwen3-${SIZE^^}-Base}")
# The base model plus <|im_end|> as an extra EOS in generation_config.json (created below if missing). Prompts use the
# chat template, but the base model only stops at <|endoftext|>; without this a response can run on into made-up
# extra turns. vLLM adds generation_config's EOS ids to its stop tokens. Same weights and tokenizer files.
MODEL_RUN=$(realpath -ms -- "${MODEL_RUN:-${MODEL}_stop-imend}")
OUT=$OUT_BASE/${ALGO^^}/$RUN
if [ "${PRINT_RUN_DIR:-0}" = 1 ]; then echo "$OUT"; exit 0; fi
NGPU=$(awk -F, '{print NF}' <<< "${CUDA_VISIBLE_DEVICES:-0}")
PROMPT_LEN=1024
MINI=$(( P / 4 ))                          # 4 policy updates per step, same for all algorithms
ACTOR_TOK=$(( 2 * (PROMPT_LEN + RESP) ))   # dynamic-bsz token budget per micro-batch (DAPO recipe formula)
INFER_TOK=$(( 3 * (PROMPT_LEN + RESP) ))
GEN_BSZ=$(( GEN_BATCH_RATIO * P ))
OVERLONG=$(awk -v r="$RESP" -v f="$OVERLONG_FRAC" 'BEGIN { print int(r * f) }')

# ---------------- rollout scheduler ----------------
ENTRY=recipe.dapo.main_dapo; SCHED_ARGS=()
if [ "$KIND" != sync ]; then   # one vLLM request per response, early stop / abort (verl/recipe/dapo/sched/)
  ENTRY=recipe.dapo.sched.main_sched
  SCHED_ARGS=(+scheduler.mode=$KIND
    actor_rollout_ref.rollout.agent.agent_loop_config_path=$VERL_DIR/recipe/dapo/sched/agent_loops.yaml
    actor_rollout_ref.rollout.agent.default_agent_loop=sched_single_turn
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class=recipe.dapo.sched.manager.SchedAgentLoopManager)
  if [ "$KIND" = tail ]; then
    SCHED_ARGS+=(+scheduler.tail.eta_prompts=$TAIL_ETA_PROMPTS +scheduler.tail.eta_responses=$TAIL_ETA_RESPONSES)
  else
    SCHED_ARGS+=(+scheduler.sorted.group_batches=$SORTED_GROUP_BATCHES)
  fi
fi

# ---------------- algorithm-specific settings ----------------
# All three use the same trainer loop (RayDAPOTrainer); GRPO and PPO run with dynamic sampling and the overlong
# penalty off. Shared: data, prompt, reward (math_verify on the last \boxed{}, +1/-1), sampling, validation,
# optimizer (verl defaults: no warmup, wd 0.01), KL off (no reference model), FSDP2 with CPU offload, seeds, steps.
case "$ALGO" in
  grpo) ALGO_ARGS=(
      algorithm.adv_estimator=grpo
      actor_rollout_ref.actor.clip_ratio_low=0.2
      actor_rollout_ref.actor.clip_ratio_high=0.2
      actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean   # original GRPO: per-sequence mean
      algorithm.filter_groups.enable=False
      reward.reward_kwargs.overlong_buffer_cfg.enable=False ) ;;
  ppo) ALGO_ARGS=(
      algorithm.adv_estimator=gae
      algorithm.gamma=1.0
      algorithm.lam=1.0
      actor_rollout_ref.actor.clip_ratio_low=0.2
      actor_rollout_ref.actor.clip_ratio_high=0.2
      actor_rollout_ref.actor.loss_agg_mode=token-mean
      algorithm.filter_groups.enable=False
      reward.reward_kwargs.overlong_buffer_cfg.enable=False
      critic.strategy=fsdp2
      critic.model.path="$MODEL_RUN"
      critic.model.use_remove_padding=True
      critic.model.enable_gradient_checkpointing=True
      critic.optim.lr=1e-5
      critic.optim.clip_grad=1.0
      critic.ppo_max_token_len_per_gpu=$INFER_TOK
      critic.fsdp.param_offload=True
      critic.fsdp.optimizer_offload=True
      critic.checkpoint.save_contents='[model,optimizer,extra]'
      trainer.critic_warmup=0 ) ;;
  dapo) ALGO_ARGS=(
      algorithm.adv_estimator=grpo
      actor_rollout_ref.actor.clip_ratio_low=0.2
      actor_rollout_ref.actor.clip_ratio_high=0.28                 # Clip-Higher
      actor_rollout_ref.actor.loss_agg_mode=token-mean             # token-level loss
      algorithm.filter_groups.enable=True                          # dynamic sampling, filtered on accuracy
      algorithm.filter_groups.metric=acc
      algorithm.filter_groups.max_num_gen_batches=$MAX_NUM_GEN_BATCHES
      reward.reward_kwargs.overlong_buffer_cfg.enable=True         # overlong reward shaping
      reward.reward_kwargs.overlong_buffer_cfg.len=$OVERLONG
      reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0
      reward.reward_kwargs.overlong_buffer_cfg.log=True
      data.gen_batch_size=$GEN_BSZ ) ;;
esac

# ---------------- resume state (real launches only) ----------------
LAST=0; SKIP_TRAIN=0; VAL_BEFORE=False; VAL_ONLY=False
if [ "${DRY_RUN:-0}" != 1 ]; then
  if [ -e "$OUT/DONE" ]; then echo "$RUN already finished ($OUT/DONE); move $OUT away to run it again"; exit 0; fi
  if [ -e "$OUT/CAPHIT" ]; then echo "$RUN hit the DAPO resampling cap before ($OUT/CAPHIT), not retried" >&2; exit 75; fi
  LAST=$(cat "$OUT/ckpt/latest_checkpointed_iteration.txt" 2>/dev/null || true); LAST=${LAST:-0}
  if [ "$LAST" != 0 ] && [ ! -d "$OUT/ckpt/global_step_$LAST" ]; then   # verl would silently start from scratch
    echo "REFUSING TO RESUME $RUN: ckpt/global_step_$LAST (latest_checkpointed_iteration.txt) is missing" >&2; exit 4
  fi
  # An earlier attempt died after saving the final checkpoint: don't train past STEPS.
  [ "$LAST" -ge "$STEPS" ] && SKIP_TRAIN=1
  # Validation runs after the checkpoint save. If an attempt died in between, there is no val record for step LAST and
  # a resume would skip it: validate the restored checkpoint first (with the final checkpoint: validate only).
  if [ "$LAST" -gt 0 ] && { [ $(( LAST % TEST_FREQ )) -eq 0 ] || [ "$LAST" -ge "$STEPS" ]; } \
     && ! grep -qsE "^\{\"step\":$LAST,.*\"val-core/" "$OUT"/metrics.*.jsonl; then
    echo "validation of step $LAST is missing: validating the restored checkpoint first"
    VAL_BEFORE=True
    if [ "$SKIP_TRAIN" = 1 ]; then SKIP_TRAIN=0; VAL_ONLY=True; fi
  fi
fi

LOGGER='[console,file,tensorboard]'
[ "${WANDB:-0}" = 1 ] && LOGGER='[console,file,tensorboard,wandb]'
TRAIN_ARGS=(
  data.train_files="$DATA_DIR/train.parquet"
  data.val_files="$DATA_DIR/val.parquet"
  data.prompt_key=prompt
  data.max_prompt_length=$PROMPT_LEN
  data.max_response_length=$RESP
  data.train_batch_size=$P
  data.truncation=error
  data.seed=$SEED
  data.val_max_samples=-1
  actor_rollout_ref.model.path="$MODEL_RUN"
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.strategy=fsdp2
  actor_rollout_ref.ref.strategy=fsdp2
  actor_rollout_ref.actor.optim.lr=1e-6
  actor_rollout_ref.actor.optim.clip_grad=1.0
  actor_rollout_ref.actor.ppo_mini_batch_size=$MINI
  actor_rollout_ref.actor.ppo_epochs=1
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_TOK
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$INFER_TOK
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$INFER_TOK
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.use_kl_loss=False
  actor_rollout_ref.actor.kl_loss_coef=0.0
  actor_rollout_ref.actor.data_loader_seed=$SEED
  actor_rollout_ref.actor.fsdp_config.param_offload=True
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
  actor_rollout_ref.actor.checkpoint.save_contents='[model,optimizer,extra,hf_model]'
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.n=$N
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization=0.7
  actor_rollout_ref.rollout.max_num_batched_tokens=$(( PROMPT_LEN + RESP ))
  actor_rollout_ref.rollout.disable_log_stats=False
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.top_p=1.0
  actor_rollout_ref.rollout.top_k=-1
  actor_rollout_ref.rollout.seed=$SEED
  actor_rollout_ref.rollout.val_kwargs.do_sample=False
  actor_rollout_ref.rollout.val_kwargs.temperature=0
  actor_rollout_ref.rollout.val_kwargs.n=1
  algorithm.use_kl_in_reward=False
  algorithm.kl_ctrl.kl_coef=0.0
  reward.reward_manager.name=dapo
  reward.custom_reward_function.path="$REWARD_FN"
  reward.custom_reward_function.name=compute_score_pm1
  reward.reward_kwargs.max_resp_len=$RESP
  "${ALGO_ARGS[@]}"
  "${SCHED_ARGS[@]}"
  trainer.project_name="${WANDB_PROJECT:-scaling-rl}"
  trainer.experiment_name="$RUN"
  trainer.logger="$LOGGER"
  trainer.n_gpus_per_node=$NGPU
  trainer.nnodes=1
  trainer.total_training_steps=$STEPS
  trainer.total_epochs=1000
  trainer.val_before_train=$VAL_BEFORE
  trainer.val_only=$VAL_ONLY
  trainer.test_freq=$TEST_FREQ
  trainer.save_freq=$SAVE_FREQ
  trainer.resume_mode=auto
  trainer.default_local_dir="$OUT/ckpt"
  trainer.rollout_data_dir="$OUT/rollouts"
  trainer.validation_data_dir="$OUT/val_generations"
  trainer.log_val_generations=0
  "$@"
)

cd "$VERL_DIR"   # the recipe package lives here
if [ "${DRY_RUN:-0}" = 1 ]; then
  set -x
  "$PYTHON" -m "$ENTRY" "${TRAIN_ARGS[@]}" --cfg job
  exit
fi

# ---------------- prepare (real launches only) ----------------
for f in "$MODEL/config.json" "$DATA_DIR/train.parquet" "$DATA_DIR/val.parquet" "$REWARD_FN"; do
  [ -e "$f" ] || { echo "ERROR: $f not found (see README: models, data)" >&2; exit 2; }
done
if [ ! -e "$MODEL_RUN/generation_config.json" ]; then   # build the <|im_end|>-stop variant: symlinks + one edited file
  mkdir -p "$MODEL_RUN"
  for f in "$MODEL"/*; do
    [ "$(basename "$f")" = generation_config.json ] || ln -sfn "$(readlink -f "$f")" "$MODEL_RUN/$(basename "$f")"
  done
  "$PYTHON" - "$MODEL/generation_config.json" "$MODEL_RUN/generation_config.json" <<'EOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
eos = cfg["eos_token_id"] if isinstance(cfg["eos_token_id"], list) else [cfg["eos_token_id"]]
cfg["eos_token_id"] = eos + [i for i in [151645] if i not in eos]   # 151645 = <|im_end|> in the Qwen3 tokenizer
json.dump(cfg, open(sys.argv[2], "w"), indent=2)
EOF
fi

ATT=$(date +%Y%m%d-%H%M%S)   # one launch = one attempt; per-attempt logs survive resumes
mkdir -p "$OUT/meta"
# A resume must use the arguments the run started with (val_before_train/val_only/logger may differ).
printf '%s\n' "${TRAIN_ARGS[@]}" > "$OUT/meta/args.$ATT.txt"
FIRST_ARGS=$(ls "$OUT"/meta/args.*.txt | head -1)
IGNORE='^trainer\.(val_before_train|val_only|logger)='
if [ "$FIRST_ARGS" != "$OUT/meta/args.$ATT.txt" ] && [ "${ALLOW_CONFIG_CHANGE:-0}" != 1 ] && ! diff \
     <(grep -vE "$IGNORE" "$FIRST_ARGS") <(grep -vE "$IGNORE" "$OUT/meta/args.$ATT.txt") \
     > "$OUT/meta/args_diff.$ATT.txt"; then
  echo "REFUSING TO RESUME $RUN: arguments differ from the first attempt ($(basename "$FIRST_ARGS")), see" \
       "$OUT/meta/args_diff.$ATT.txt; move $OUT away to start over, or ALLOW_CONFIG_CHANGE=1" >&2
  exit 4
fi
LOG=$OUT/train.$ATT.log
ln -sfn "train.$ATT.log" "$OUT/train.log"   # train.log = latest attempt
echo "attempt=$ATT run=$RUN start=$(date -Is) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} resumed_from_step=$LAST" \
     "commit=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)" >> "$OUT/meta/run_info.txt"

export DAPO_ATTEMPT=$ATT                               # tags token_accounting.jsonl records
export VERL_FILE_LOGGER_PATH=$OUT/metrics.$ATT.jsonl   # every logged metric, one JSON line per step
export TENSORBOARD_DIR=$OUT/tensorboard
export DAPO_TOKEN_LOG=$OUT/token_accounting.jsonl      # per-step, per-round generated-token accounting
if [ "$KIND" != sync ]; then export SCHED_LEDGER=$OUT/sched_ledger.jsonl; fi   # tail/sorted: per-request outcomes
if [ "${WANDB:-0}" = 1 ]; then export WANDB_MODE=${WANDB_MODE:-offline} WANDB_DIR=$OUT; fi
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy   # Ray / vLLM talk over localhost
export RAY_ADDRESS=local   # always a private Ray cluster, never one started elsewhere with `ray start`
# Unique per launch: verl's weight-sync ZMQ socket path; without it concurrent runs on one host collide.
VERL_ZMQ_TAG=$(printf '%s' "$RUN-$ATT-$$" | md5sum | cut -c1-10); export VERL_ZMQ_TAG

# ---------------- train ----------------
set +e   # record the exit code instead of stopping here
status=0
if [ "$SKIP_TRAIN" = 1 ]; then
  echo "final checkpoint global_step_$LAST exists; skipping training" | tee -a "$LOG"
else
  set -x
  "$PYTHON" -m "$ENTRY" "${TRAIN_ARGS[@]}" 2>&1 | tee -a "$LOG"
  status=${PIPESTATUS[0]}
  set +x
fi
if [ "$status" -ne 0 ] && grep -q "Generated too many" "$LOG"; then
  echo "DAPO hit max_num_gen_batches=$MAX_NUM_GEN_BATCHES -> recorded as a failed run (exit 75)" | tee -a "$LOG"
  status=75; date -Is > "$OUT/CAPHIT"
fi

# ---------------- MATH-500 on the final model of core runs (s1/s2/s3) ----------------
if [ "$status" -eq 0 ] && [ "$CORE" = 1 ]; then
  HF=$OUT/ckpt/global_step_$STEPS/actor/huggingface
  if [ -d "$HF" ]; then
    # one retry: vLLM's memory profiling can fail while the trainer's GPU memory is still being released
    for try in 1 2; do
      if [ "$try" = 2 ]; then echo "MATH-500 eval failed (exit $status); retrying in 90 s" | tee -a "$LOG"; sleep 90; fi
      "$PYTHON" "$SCRIPT_DIR/eval_math500.py" --model "$HF" --tokenizer "$MODEL" --data "$DATA_DIR/math500.parquet" \
        --out "$OUT/eval_math500" --max_tokens "$RESP" 2>&1 | tee -a "$OUT/eval_math500.log"
      status=${PIPESTATUS[0]}
      [ "$status" -eq 0 ] && break
    done
  else
    echo "ERROR: final HF checkpoint not found at $HF" | tee -a "$LOG"; status=3
  fi
fi
echo "end=$(date -Is) exit=$status" >> "$OUT/meta/run_info.txt"
if [ "$status" -eq 0 ]; then date -Is > "$OUT/DONE"; fi
exit "$status"
