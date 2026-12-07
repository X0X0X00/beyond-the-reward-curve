#!/usr/bin/env bash
# Run several runs with scripts/run_0.6b.sh: one after another, or one worker per GPU. It runs in the foreground (use
# tmux or nohup for long batches) and returns when every run has ended, with a summary.
#
#   scripts/run_batch.sh 0.6b-grpo-sync-s1 0.6b-grpo-sync-s2       # GPU 0, one after another
#   GPUS="0 1 2 3" scripts/run_batch.sh runs.txt                    # 4 workers, one per GPU
#   GPUS="0,1 2,3" scripts/run_batch.sh runs_4b.txt -- \
#       'actor_rollout_ref.actor.optim.override_optimizer_config={foreach:false}'   # 4B: one worker per GPU pair
#
# Arguments: run names and/or files that list run names (one per line, '#' starts a comment). Everything after `--`
#   is passed to every run as extra hydra overrides.
# GPUS: space-separated GPU units, default "0". A unit is what one run gets as CUDA_VISIBLE_DEVICES ("0", or "0,1" for
#   a 2-GPU run). Runs are dealt to the units round-robin in list order; each worker runs its share one after another.
#   The GPUs are assumed to be free.
# Paths: every run directory comes from scripts/run_0.6b.sh itself (PRINT_RUN_DIR=1), so a batch uses the same settings
#   as a single run, whether they were edited in run_0.6b.sh or given as environment variables (OUT_BASE, ...).
#   Each run's terminal output is appended to $OUT_BASE/logs/<run>.log. Runs that already have DONE are skipped.
#   A failed run does not stop the batch; starting the same batch again skips the finished runs and resumes the others
#   from their last checkpoint.
# Exit code: 0 if every run is DONE (or was already), 1 otherwise.
# RUN_SCRIPT=<script> replaces scripts/run_0.6b.sh (e.g. a stub for testing; with PRINT_RUN_DIR=1 it must print the
#   run's absolute output directory). Other variables (MODEL, OUT_BASE, DRY_RUN, ...) are passed through to it.
set -uo pipefail
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
RUN_SCRIPT=${RUN_SCRIPT:-$SCRIPT_DIR/run_0.6b.sh}
read -r -a UNITS <<< "${GPUS:-0}"

RUNS=(); EXTRA=()
add_run() { local r; for r in "${RUNS[@]+"${RUNS[@]}"}"; do [ "$r" = "$1" ] && return; done; RUNS+=("$1"); }
while [ $# -gt 0 ]; do
  if [ "$1" = -- ]; then shift; EXTRA=("$@"); break; fi
  if [ -f "$1" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
      read -r name _ <<< "${line%%#*}"
      [ -n "${name:-}" ] && add_run "$name"
    done < "$1"
  else
    add_run "$1"
  fi
  shift
done
if [ ${#RUNS[@]} -eq 0 ] || [ ${#UNITS[@]} -eq 0 ]; then
  echo "usage: [GPUS=\"0 1 ...\"] scripts/run_batch.sh RUN_OR_LIST_FILE... [-- hydra overrides...]" >&2; exit 2
fi
RESULTS=$(mktemp); trap 'rm -f "$RESULTS"' EXIT
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

worker() {  # worker <unit> <run>...: the runs of one GPU unit, one after another
  local unit=$1 run out logs rc st; shift
  for run in "$@"; do
    out=$(PRINT_RUN_DIR=1 "$RUN_SCRIPT" "$run" 2>&1 < /dev/null); rc=$?   # $OUT_BASE/<ALGO>/<run>, or an error
    if [ "$rc" -ne 0 ] || [ "${out:0:1}" != / ]; then
      [ "$rc" -ne 0 ] || rc=2
      log "fail  $run: $out"; printf 'FAILED\t%s\t%s\n' "$run" "$rc" >> "$RESULTS"; continue
    fi
    if [ -e "$out/DONE" ]; then
      log "skip  $run (already DONE)"; printf 'SKIPPED\t%s\t0\n' "$run" >> "$RESULTS"; continue
    fi
    logs=${out%/*/*}/logs; mkdir -p "$logs"
    log "start $run on GPU $unit (log: $logs/$run.log)"
    CUDA_VISIBLE_DEVICES=$unit "$RUN_SCRIPT" "$run" ${EXTRA[@]+"${EXTRA[@]}"} >> "$logs/$run.log" 2>&1 < /dev/null
    rc=$?
    case $rc in 0) st=DONE ;; 75) st=CAPHIT ;; *) st=FAILED ;; esac
    log "end   $run on GPU $unit: exit $rc ($st)"
    printf '%s\t%s\t%s\n' "$st" "$run" "$rc" >> "$RESULTS"
  done
}

# Ctrl-C / kill: stop every run of the batch. Background jobs of a script ignore SIGINT, so send TERM to each worker
# and everything below it (worker first, so it cannot start its next run). Only workers that are still children of
# this script are signalled: the PID of a worker that finished earlier may belong to another process by now.
PIDS=()
tree() { local c; echo "$1"; for c in $(pgrep -P "$1"); do tree "$c"; done; }
stop_all() {
  local p
  log "interrupted: stopping all runs"
  for p in "${PIDS[@]+"${PIDS[@]}"}"; do
    [ "$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')" = "$$" ] && kill -TERM $(tree "$p") 2>/dev/null
  done
  exit 130
}
trap stop_all INT TERM

log "${#RUNS[@]} runs on GPU units: ${UNITS[*]}"
for w in "${!UNITS[@]}"; do
  share=()
  for i in "${!RUNS[@]}"; do [ $(( i % ${#UNITS[@]} )) -eq "$w" ] && share+=("${RUNS[$i]}"); done
  [ ${#share[@]} -gt 0 ] || continue
  worker "${UNITS[$w]}" "${share[@]}" &
  PIDS+=($!)
done
wait

echo "==== summary"
declare -A ST RC
while IFS=$'\t' read -r st run rc; do ST[$run]=$st; RC[$run]=$rc; done < "$RESULTS"
declare -A COUNT
for run in "${RUNS[@]}"; do
  st=${ST[$run]:-UNKNOWN}; COUNT[$st]=$(( ${COUNT[$st]:-0} + 1 ))
  printf '%-8s %-28s exit %s\n' "$st" "$run" "${RC[$run]:--}"
done
echo "DONE ${COUNT[DONE]:-0}, SKIPPED (already done) ${COUNT[SKIPPED]:-0}, CAPHIT ${COUNT[CAPHIT]:-0}," \
     "FAILED ${COUNT[FAILED]:-0}, of ${#RUNS[@]}"
[ $(( ${COUNT[DONE]:-0} + ${COUNT[SKIPPED]:-0} )) -eq ${#RUNS[@]} ]
