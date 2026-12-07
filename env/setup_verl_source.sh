#!/usr/bin/env bash
# Install this repo's verl (~/scaling-rl/verl) editable into conda env <NAME> (default: scaling-rl).
#
# Default: the source is already in this git repo: ~/scaling-rl/verl = verl v0.9.1 (1876b06) + verl-recipe ce7cf39 +
# our changes (env/patches/*.patch; listed in the README). Nothing is downloaded; after `git clone` of this repo
# the env installs offline.
#
# FROM_UPSTREAM=1 VERL_DEST=<dir> [NO_INSTALL=1] setup_verl_source.sh [NAME]: rebuild the same tree from GitHub
# instead, outside the repo (provenance check): clone verl v0.9.1, move the recipe submodule from the pinned e7f8895
# (does not import with verl 0.9.1) to ce7cf39, apply every patch below (all our changes: recipe token
# accounting, the Tail/Sorted schedulers in recipe/dapo/sched, the per-run ZMQ socket tag in verl's vLLM rollout),
# then check every tracked file of this repo's verl/ against the rebuilt tree. A patch that neither applies nor is
# already applied stops the script. NO_INSTALL=1 only rebuilds and checks; installing needs NAME given explicitly
# (the default env scaling-rl is the one the experiments run in).
# Patches: git diff against upstream verl v0.9.1 (recipe: against ce7cf39)
set -euo pipefail
NAME=${1:-scaling-rl}
HERE=$(dirname "$(readlink -f "$0")")
REPO=$(dirname "$HERE")
PY=$HOME/miniconda3/envs/$NAME/bin/python

if [ "${FROM_UPSTREAM:-0}" != 1 ]; then
  DEST=$REPO/verl
  [ -d "$DEST/verl" ] || { echo "no verl source at $DEST" >&2; exit 1; }
  "$PY" -m pip install -q --no-deps -e "$DEST"
  echo "verl source: $DEST (scaling-rl $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'))"
  exit 0
fi

DEST=${VERL_DEST:?FROM_UPSTREAM=1 needs VERL_DEST=<directory outside the repo>}
if [ "${NO_INSTALL:-0}" != 1 ] && [ $# -lt 1 ]; then
  echo "FROM_UPSTREAM=1 would point env '$NAME' at $DEST: pass the env name explicitly," \
       "or NO_INSTALL=1 to rebuild and check only" >&2
  exit 2
fi
VERL_COMMIT=1876b06d0a3e4e71e06230be10af14492ca8a75b     # tag v0.9.1
RECIPE_COMMIT=ce7cf39af369dbad8e603534bcffa2113e358697   # verl-recipe, 2026-09-14
RECIPE_PATCHES=(verl-recipe-ce7cf39-dapo-token-accounting.patch verl-recipe-ce7cf39-dapo-sched.patch)
VERL_PATCHES=(verl-v0.9.1-vllm-zmq-tag.patch)
# GitHub can drop TLS connections mid-transfer: retry network steps.
retry() { local i; for i in 1 2 3 4 5; do "$@" && return 0; echo "retry $i/5: $*" >&2; sleep 15; done; return 1; }
apply_patch() {  # <dir> <patch>: apply, or accept it as already applied; a conflict stops the script
  local p=$HERE/patches/$2
  if git -C "$1" apply --check "$p" 2>/dev/null; then
    git -C "$1" apply "$p" && echo "applied $2"
  elif git -C "$1" apply --check -R "$p" 2>/dev/null; then
    echo "already applied: $2"
  else
    echo "patch $2 does not apply in $1 (conflict):" >&2
    git -C "$1" apply --check "$p" >&2 || true
    exit 1
  fi
}
check_tree() {  # every tracked file of $REPO/verl must be in $DEST with the same blob (symlinks: target) and mode
  local meta path blob mode got n=0 bad=0
  while IFS=$'\t' read -r -d '' meta path; do
    mode=${meta%% *}; blob=${meta#* }; blob=${blob%% *}; path=${path#verl/}; n=$((n + 1))
    if [ "$mode" = 120000 ]; then
      got=$([ -L "$DEST/$path" ] && printf '%s' "$(readlink "$DEST/$path")" | git hash-object --stdin || true)
    else
      got=$([ -f "$DEST/$path" ] && [ ! -L "$DEST/$path" ] && git hash-object "$DEST/$path" || true)
      if [ -n "$got" ] && [ "$mode" = 100755 ] && [ ! -x "$DEST/$path" ]; then got="$got, not executable"; fi
      if [ -n "$got" ] && [ "$mode" = 100644 ] && [ -x "$DEST/$path" ]; then got="$got, executable"; fi
    fi
    [ "$got" = "$blob" ] || { echo "differs from the repo's verl/: $path${got:+ ($got)}" >&2; bad=$((bad + 1)); }
  done < <(git -C "$REPO" ls-files -s -z -- verl)
  [ "$n" -gt 0 ] || { echo "no tracked verl/ files in $REPO to check against" >&2; return 1; }
  [ "$bad" = 0 ] || { echo "$bad of $n files differ: the patch set is incomplete or stale" >&2; return 1; }
  echo "checked $n tracked files of $REPO/verl: identical in $DEST"
}
mkdir -p "$(dirname "$DEST")"
if [ ! -d "$DEST/.git" ]; then
  retry git clone -q --depth 1 --branch v0.9.1 https://github.com/verl-project/verl.git "$DEST"
fi
[ "$(git -C "$DEST" rev-parse HEAD)" = "$VERL_COMMIT" ] || { echo "unexpected verl commit in $DEST" >&2; exit 1; }
if [ "$(git -C "$DEST/recipe" rev-parse HEAD 2>/dev/null)" != "$RECIPE_COMMIT" ]; then   # a rerun keeps the patched tree
  retry git -C "$DEST" submodule update --init --depth 1 recipe
  retry git -C "$DEST/recipe" fetch -q --depth 1 origin "$RECIPE_COMMIT"
  git -C "$DEST/recipe" checkout -q "$RECIPE_COMMIT"
fi
for p in "${RECIPE_PATCHES[@]}"; do apply_patch "$DEST/recipe" "$p"; done
for p in "${VERL_PATCHES[@]}"; do apply_patch "$DEST" "$p"; done
check_tree
if [ "${NO_INSTALL:-0}" = 1 ]; then
  echo "verl source rebuilt from GitHub at $DEST and checked; not installed (NO_INSTALL=1)"
  exit 0
fi
"$PY" -m pip install -q --no-deps -e "$DEST"
echo "verl source rebuilt from GitHub at $DEST (recipe $(git -C "$DEST/recipe" rev-parse --short HEAD) + patches), installed into $NAME"
