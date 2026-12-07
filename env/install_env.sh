#!/usr/bin/env bash
# Build the experiment environment from scratch:  ~/scaling-rl/env/install_env.sh [ENV_NAME, default scaling-rl]
# One env serves GRPO, PPO and DAPO (and the Tail / Sorted schedulers).
#   1. conda env <NAME> with Python 3.12 (conda-forge)
#   2. the exact package set of env/requirements-lock.txt (pip, --no-deps, so nothing is re-resolved)
#   3. verl source ~/scaling-rl/verl (in this git repo: v0.9.1 + verl-recipe ce7cf39 + our changes), editable
# PIP_INDEX_URL is set to pypi.org and proxy variables are cleared. The two GitHub-hosted wheels (flash-attn,
# flashinfer-jit-cache) are taken from $WHEEL_CACHE when a file there has the sha256 pinned in the lock file;
# otherwise pip downloads them (with retries).
set -euo pipefail
NAME=${1:-scaling-rl}
HERE=$(dirname "$(readlink -f "$0")")
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export PIP_INDEX_URL=https://pypi.org/simple PIP_DISABLE_PIP_VERSION_CHECK=1

echo ">> [$(date +%T)] conda env $NAME"
~/miniconda3/bin/conda create -y -q -n "$NAME" --override-channels -c https://conda.anaconda.org/conda-forge python=3.12
PY=$HOME/miniconda3/envs/$NAME/bin/python

echo ">> [$(date +%T)] exact package set (requirements-lock.txt)"
WHEEL_CACHE=${WHEEL_CACHE:-$HOME/.cache/scaling-rl/wheels}
REQ=$(mktemp --suffix=.txt)
$PY - "$HERE/requirements-lock.txt" "$WHEEL_CACHE" > "$REQ" <<'PYEOF'
import hashlib, os, re, sys, urllib.parse
lock, cache = sys.argv[1], sys.argv[2]
for line in open(lock):
    m = re.match(r"^(\S+) @ (https://\S+)#sha256=([0-9a-f]{64})\s*$", line)
    if m:
        local = os.path.join(cache, urllib.parse.unquote(m.group(2).rsplit("/", 1)[1]))
        if os.path.exists(local) and hashlib.sha256(open(local, "rb").read()).hexdigest() == m.group(3):
            print(f"{m.group(1)} @ file://{local}#sha256={m.group(3)}")
            print(f"using cached {local}", file=sys.stderr)
            continue
    print(line, end="")
PYEOF
$PY -m pip install -q --no-deps --retries 10 --timeout 60 -r "$REQ"
rm -f "$REQ"

echo ">> [$(date +%T)] verl source + recipe patch (editable)"
"$HERE/setup_verl_source.sh" "$NAME"

echo ">> [$(date +%T)] checks"
$PY -m pip check
cd /tmp && $PY -c "import torch, flash_attn, vllm, verl; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| verl at', verl.__file__)"
echo ">> [$(date +%T)] done: $NAME"
