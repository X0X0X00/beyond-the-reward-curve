# Beyond the Reward Curve

Code for our paper **Beyond the Reward Curve: What Transfers from Small RL Pilots?** (Zhenhao Zhang, Shuang Feng, Xinyi Yang; Columbia University).

Paper: [arXiv:2612.19411](https://arxiv.org/abs/2612.19411)

We ask what a small reinforcement-learning pilot can tell us about the next, larger run. Over 243 GRPO, PPO and DAPO runs on Qwen3-0.6B/1.7B/4B-Base under three rollout schedules (Sync, RollPacker-style tail batching and SortedRL), we measure the systems cost of RL post-training, replay schedule decisions across model sizes, and test the transfer prospectively at 8B on a new machine and with replicated controls at 0.6B.

> This repository contains our modified verl (`verl/`), the environment setup (`env/`), a minimal launcher, batch runner and evaluation script (`scripts/`), the scripts that rebuild the cost tables and figures (`paper/`), and the code of the transfer study (`transfer/`).

---

## Layout

```
scaling-rl/
├── verl/                           # verl v0.9.1 (1876b06) + verl-recipe ce7cf39, with our changes
│   ├── recipe/dapo/
│   │   ├── main_dapo.py                # entry point for Sync runs (GRPO / PPO / DAPO)
│   │   ├── dapo_ray_trainer.py         # shared training loop (Sync), with token-accounting hooks
│   │   ├── token_accounting.py         # per-step token and generation-round accounting (Sync)
│   │   └── sched/                      # Tail and Sorted rollout schedulers
│   │       ├── main_sched.py               # entry point for Tail / Sorted runs (+scheduler.mode=tail|sorted)
│   │       ├── trainer.py                  # SchedRayDAPOTrainer: collects the batch by scheduler, trains as Sync
│   │       ├── policies.py                 # TailPolicy / SortedPolicy, round tracking, resampling cap
│   │       ├── accounting.py               # per-step token accounting (Tail / Sorted)
│   │       ├── manager.py                  # streams one request per response, aborts on demand
│   │       ├── agent_loop.py               # single-turn agent loop with our request ids
│   │       ├── agent_loops.yaml            # registers that agent loop
│   │       └── vllm_server.py              # vLLM server that aborts single requests
│   └── verl/workers/rollout/vllm_rollout/  # per-run ZMQ socket path (VERL_ZMQ_TAG) for concurrent runs
├── env/
│   ├── requirements.txt                # main packages
│   ├── requirements-lock.txt           # all 261 packages, pinned
│   ├── install_env.sh                  # builds the conda env from the lock file
│   ├── setup_verl_source.sh            # installs this repo's verl (editable)
│   └── patches/                        # our changes as patches against upstream verl v0.9.1 / recipe ce7cf39
├── scripts/
│   ├── prepare_math_data.py            # builds data/math_rl/{train,val,math500}.parquet
│   ├── run_0.6b.sh                     # runs ONE experiment, picked by name (e.g. 0.6b-dapo-sync-s1)
│   ├── run_batch.sh                    # runs a list of experiments, one after another or one worker per GPU
│   ├── eval_math500.py                 # MATH-500 evaluation (greedy) of a final checkpoint
│   ├── reward_math_verify.py           # reward: math_verify on the last \boxed{}, +1 / -1
│   ├── summarize_runs.py               # run outputs -> per-step / per-run tables and the algorithm comparison
│   └── cost_model.py                   # stage-wise cost model: fit, frozen predictions for a larger size, scoring
├── paper/                          # data, scripts, figures and tables of the cost study (see paper/README.md)
├── transfer/                       # code of the transfer study (see "Transfer study" below)
│   ├── replay.py                       # replays the 42 cross-size schedule decisions from paper/data
│   ├── calibrate.py                    # held-out calibration of the cost forecast
│   ├── tables.py                       # summary tables of the replay and calibration
│   ├── freeze.py, protocol.json        # the frozen prospective protocol and its checksum
│   ├── test_transfer.py                # unit tests of the replay
│   ├── anvil/score.py                  # reads Slurm accounting and verl logs of the prospective runs
│   ├── analysis/                       # tables of the prospective runs and controls
│   │   ├── replay/                         # decision replay, pilot windows, simulator and prospective rules
│   │   └── a19/                            # the two independent analyses of the replicated controls (A/, B/) and their reconciliation
│   └── figures/                        # figure scripts of the transfer study
├── .gitignore
├── LICENSE                         # Apache-2.0
└── README.md
```

- **Sync**: all three algorithms use one training loop, `RayDAPOTrainer` in `dapo_ray_trainer.py`; GRPO, PPO and DAPO differ only in config (advantage estimator, critic, clip ratio, loss aggregation, dynamic sampling, overlong penalty).
- **Tail / Sorted**: `sched/` changes only how a step's batch is collected. Once the batch is collected, the rest of the step is a verbatim copy of the Sync loop, so the three algorithms train exactly as in Sync. Each step keeps complete groups only (n finished responses per prompt), and every response is generated with the current weights; unfinished requests are aborted and regenerated later.
- **Token accounting**: Sync and Tail / Sorted log the same metric names (`tokens/attempted_response`, `tokens/accepted_response`, `dapo/gen_rounds`, `dapo/acceptance_rate`, ...), and every step checks that attempted tokens add up (Sync: accepted + filtered + surplus; Tail / Sorted also count extra and aborted responses).

## Environment (one conda env `scaling-rl` for all algorithms and schedules)

| Package | Version |
|---|---|
| Python | 3.12.15 |
| torch | 2.11.0 (CUDA 13.0, driver 580) |
| vLLM | 0.24.0 |
| verl | 0.9.1 (`1876b06`), recipe `ce7cf39`, plus this repo's changes |
| flash-attn | 2.8.3, wheel built for torch 2.11 |
| flashinfer | 0.6.12 + cubin + jit-cache |
| transformers | 5.9.0 |
| ray | 2.59.0 |

- `env/requirements.txt`: main packages.
- `env/requirements-lock.txt`: all 261 packages, pinned.

Setup (requires `~/miniconda3`):

```bash
git clone https://github.com/X0X0X00/beyond-the-reward-curve.git ~/scaling-rl
~/scaling-rl/env/install_env.sh   # conda env + pinned packages + this repo's verl (editable)
```

## Models and data

```bash
cd ~/scaling-rl
conda activate scaling-rl
hf download Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --local-dir models/Qwen3-0.6B-Base
hf download DigitalLearningGmbH/MATH-lighteval --repo-type dataset --revision 0530c78699ea5e8eb5530600900e1f328b48acad \
    --include "data/*" --local-dir data/MATH-lighteval
hf download HuggingFaceH4/MATH-500 --repo-type dataset --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be \
    --local-dir data/MATH-500
python scripts/prepare_math_data.py        # -> data/math_rl/{train,val,math500}.parquet + split.json
```

- MATH train (7500 problems), minus prompts over 1024 tokens, problems without a usable answer and overlaps with the validation set, split with a fixed seed into **train 6990 + val 500** (val is used at steps 50/100). MATH-500 is used only after training. With these revisions the three parquets are row-for-row the ones we used.
- Prompt: chat template + "Let's think step by step and output the final answer within \boxed{}." Reward: +1 / -1 from math_verify on the last `\boxed{}`, the same for all three algorithms.
- On the first real launch, `run_0.6b.sh` creates `models/Qwen3-0.6B-Base_stop-imend`: symlinks to the base model plus a `generation_config.json` that also stops at `<|im_end|>` (the base model otherwise stops only at `<|endoftext|>` and can keep writing new chat turns).

## Run one experiment

```bash
CUDA_VISIBLE_DEVICES=0 scripts/run_0.6b.sh 0.6b-dapo-sync-s1
DRY_RUN=1 scripts/run_0.6b.sh 0.6b-ppo-tail-n16                               # print the hydra config only
CUDA_VISIBLE_DEVICES=0 scripts/run_0.6b.sh 0.6b-grpo-sync-s1 key=value ...    # extra hydra overrides go last and win
tail -f outputs/DAPO/0.6b-dapo-sync-s1/train.log
```

Each call runs **one** experiment, and its name sets the whole configuration: `<size>-<algo>-<sched>-<variant>`.

- `algo`: `grpo` | `ppo` | `dapo`
- `sched`: `sync` (the recipe's stock loop, `recipe.dapo.main_dapo`) | `tail` (RollPacker-style tail batching) | `sorted` (SortedRL, on-policy); `tail` / `sorted` use `recipe.dapo.sched.main_sched`
- `variant`:

| Variant | Difference from the core config | Steps | Seed | MATH-500 after training |
|---|---|---|---|---|
| `s1` / `s2` / `s3` | none (128 prompts x 8 responses per step, 2K response limit) | 100 | 1 / 2 / 3 | yes |
| `len1k` / `len4k` | response limit 1K / 4K | 50 | 1 | no |
| `n4` / `n16` | 4 / 16 responses per prompt | 50 | 1 | no |
| `p64` / `p256` | 64 / 256 prompts per step | 50 | 1 | no |

**What to change**

- **Paths** (`REPO`, `VERL_DIR`, `PYTHON`, `MODELS_DIR`, `DATA_DIR`, `OUT_BASE`, `REWARD_FN`) are in one block at the top of `run_0.6b.sh`. Edit them there or override them with environment variables, e.g. `OUT_BASE=/data/out scripts/run_0.6b.sh ...`. Defaults are relative to the repo. Optional: `MODEL=<dir>`, `RAY_TMPDIR=<short dir>`, `WANDB=1` (offline wandb).
- **Algorithm, schedule, variant**: change the run name, e.g. `0.6b-ppo-sorted-s2` or `0.6b-grpo-tail-len4k`. Add any other hydra override after the name.
- **Model size**: the first part of the name picks `models/Qwen3-<size>-Base` (or set `MODEL`); everything else stays the same.
  - **1.7B**: one GPU, as for 0.6B: `CUDA_VISIBLE_DEVICES=0 scripts/run_0.6b.sh 1.7b-dapo-sync-s1`
  - **4B**: two GPUs per run, and AdamW without `foreach` (with it the 4B actor does not fit in 40 GB). PPO also needs it for the critic. The run uses a lot of host RAM (parameters and optimizer are offloaded to CPU).
    ```bash
    CUDA_VISIBLE_DEVICES=0,1 scripts/run_0.6b.sh 4b-grpo-sync-s1 \
        'actor_rollout_ref.actor.optim.override_optimizer_config={foreach:false}'
    CUDA_VISIBLE_DEVICES=2,3 scripts/run_0.6b.sh 4b-ppo-sync-s1 \
        'actor_rollout_ref.actor.optim.override_optimizer_config={foreach:false}' \
        'critic.optim.override_optimizer_config={foreach:false}'
    ```
- **Resume**: launch the same name again; it continues from the latest checkpoint (steps 50 / 100 only). A run with `DONE` is skipped.
- **Exit codes**: `0` done; `75` DAPO hit its resampling cap (6 generation rounds per step), recorded as a failed run (`CAPHIT`) and not retried; `2` bad name or missing model/data; `4` resume refused (the latest checkpoint is missing, or the arguments changed; `ALLOW_CONFIG_CHANGE=1` accepts a change).

## Batch runs

```bash
cat > runs.txt <<'EOF'
# one run name per line
0.6b-grpo-sync-s1
0.6b-grpo-sync-s2
0.6b-grpo-sync-s3
EOF
scripts/run_batch.sh runs.txt                            # GPU 0, one after another
GPUS="0 1 2 3" scripts/run_batch.sh runs.txt             # one worker per GPU
GPUS="0,1 2,3" scripts/run_batch.sh runs_4b.txt -- \
    'actor_rollout_ref.actor.optim.override_optimizer_config={foreach:false}'   # 4B: one worker per GPU pair
```

- Arguments are run names and/or list files. Everything after `--` is passed to every run (put 4B PPO in its own list, with the critic override as well).
- Runs are dealt to the `GPUS` units round-robin; the script does not check whether a GPU is free.
- It runs in the foreground and ends with a summary (`DONE` / `SKIPPED` / `CAPHIT` / `FAILED`). Each run's output is appended to `outputs/logs/<run>.log`. Starting the same batch again skips finished runs and resumes the others. Ctrl-C stops the whole batch.

## Evaluation (MATH-500)

Core runs (`s1` / `s2` / `s3`) are evaluated automatically after training: greedy decoding, max length = the run's response limit, same prompt and reward as training. To run it by hand:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_math500.py \
    --model     outputs/DAPO/0.6b-dapo-sync-s1/ckpt/global_step_100/actor/huggingface \
    --tokenizer models/Qwen3-0.6B-Base \
    --out       outputs/DAPO/0.6b-dapo-sync-s1/eval_math500 \
    --max_tokens 2048
```

It writes `summary.json` (accuracy overall / by level / by subject, mean length, clipped responses, time) and `generations.jsonl` (one line per problem). `--data data/math_rl/val.parquet` evaluates the 500 validation problems instead.

## Outputs

Each run writes to `outputs/<GRPO|PPO|DAPO>/<run>/`:

| File | Content |
|---|---|
| `train.log` | training log of the latest launch (`train.<attempt>.log` per launch) |
| `metrics.<attempt>.jsonl` | every metric verl logs, one line per step (timings, `val-core/...`) |
| `token_accounting.jsonl` | per-step token accounting (attempted / accepted / filtered / surplus) |
| `sched_ledger.jsonl` | Tail / Sorted only: the outcome of every generation request |
| `ckpt/global_step_<N>/` | checkpoints; `actor/huggingface` holds the HF weights |
| `eval_math500/` | MATH-500 results (core runs) |
| `meta/` | hydra overrides of each launch, start / end time, exit code, repo commit |
| `DONE` / `CAPHIT` | finished / DAPO hit the resampling cap |

## Transfer study

The scripts in `transfer/` need Python 3.10+ (`analysis/replay` and `analysis/a19` also need numpy). The decision replay and the calibration run on the measurements already in `paper/data/`; their outputs go to `transfer/results/` (git-ignored):

```bash
python3 transfer/replay.py       # the 42 cross-size decisions under each selection rule
python3 transfer/calibrate.py    # held-out calibration of the forecast
python3 transfer/tables.py       # summary tables
```

The other scripts read the outputs of training runs (`metrics.*.jsonl`, `token_accounting.jsonl`, `sched_ledger.jsonl` and the validation generations written by `scripts/run_0.6b.sh`); the docstring at the top of each script describes its inputs. The vLLM replays and sampling probes in `transfer/analysis/replay/` need a GPU; the rest run on CPU.

## Analysis (cost tables and cost model)

Both scripts need only numpy and the standard library. Their outputs go to `results/` (git-ignored).

```bash
# per-step and per-run tables, plus the algorithm comparison (mean +- std over seeds of the core runs)
python scripts/summarize_runs.py --out-base outputs --size 0.6b --outdir results/0.6b

# fit Y_s = alpha_s * W_s + beta_s per stage on 0.6B Sync steps (prints R2 and leave-one-run-out error)
python scripts/cost_model.py fit --steps results/0.6b/steps.csv --sched sync --out results/model_0.6b.json

# freeze predictions for every 1.7B configuration BEFORE anyone looks at 1.7B results, and share both files
python scripts/cost_model.py predict --model results/model_0.6b.json --runs results/0.6b/runs.csv --target 1.7b \
    --out results/predictions_1.7b.csv          # also writes predictions_1.7b.csv.freeze.json (sha256)

# after the 1.7B runs: relative error, rank correlation, and the prediction with measured 1.7B token counts
python scripts/summarize_runs.py --out-base outputs --size 1.7b --outdir results/1.7b
python scripts/cost_model.py score --model results/model_0.6b.json --pred results/predictions_1.7b.csv \
    --steps results/1.7b/steps.csv
```

- **Steady state**: the first 2 steps of every launch attempt are dropped, and so are weight-sync stalls; step time excludes checkpoint saving.
- **Work per stage** comes from the Qwen3 architecture (built in for 0.6B / 1.7B / 4B, plus an untested 8B entry; `--config SIZE=config.json` overrides it) and each step's token counts. The formulas are at the top of `cost_model.py`.
- **Timing needs a dedicated GPU**: runs that share a machine compete for CPU and host memory (parameters and optimizer are offloaded), so their step times are not comparable.

## Paper tables and figures

`paper/` holds the measured per-run tables behind the paper and the scripts that rebuild its tables and figures from them, offline and on CPU. See `paper/README.md`.

## License

Apache-2.0 (`LICENSE`). `verl/` is a modified copy of [verl](https://github.com/verl-project/verl) and keeps its upstream Apache-2.0 license and notices.
