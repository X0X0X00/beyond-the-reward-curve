"""Reward for the MATH RL experiments: math_verify on the last \\boxed{} answer.

Plug into verl with
    reward.custom_reward_function.path=<repo>/scripts/reward_math_verify.py
    reward.custom_reward_function.name=compute_score_pm1    # 1 / -1  (DAPO recipe convention; all our runs, all algorithms)
                                  or  compute_score        # 1 / 0

Returns a dict so the DAPO reward manager keeps `acc` separate from `score`:
  score     reward before the DAPO overlong penalty (the manager adds the penalty to it)
  acc       1.0 if the boxed answer is equivalent to the gold answer, else 0.0;
            DAPO dynamic sampling must filter on this (algorithm.filter_groups.metric=acc),
            because score varies with length once the overlong penalty is on
  has_boxed 1.0 if the response contains a \\boxed{} answer (truncated responses usually don't)
A response without \\boxed{} is wrong, so the model is held to the boxed format the prompt asks for.

math_verify uses signal-based timeouts, which only work in a main thread, while verl calls
compute_score from executor threads; verification therefore runs in a small spawn-process pool.
"""

import multiprocessing
import os
import re
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool

_pool = None
_pool_lock = threading.Lock()
TIMEOUT_S = 10.0


def _get_pool(reset=False):
    global _pool
    with _pool_lock:
        if reset and _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)
            _pool = None
        if _pool is None:
            _pool = ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"))
        return _pool


def last_boxed_only_string(string: str):
    """Last \\boxed{...} / \\fbox{...} substring with balanced braces (or brace-less "\\boxed x"); None if absent."""
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    if string.startswith("\\boxed ", idx):
        return "\\boxed " + string[idx + len("\\boxed ") :].split("$")[0]
    i, depth = idx, 0
    while i < len(string):
        if string[i] == "{":
            depth += 1
        elif string[i] == "}":
            depth -= 1
            if depth == 0:
                return string[idx : i + 1]
        i += 1
    return None


def remove_boxed(s: str) -> str:
    for left in ("\\boxed{", "\\fbox{"):
        if s.startswith(left) and s.endswith("}"):
            return s[len(left) : -1]
    if s.startswith("\\boxed "):
        return s[len("\\boxed ") :]
    return s


def normalize(s: str) -> str:
    """Make answers parseable by math_verify; applied identically to gold and prediction.

    math_verify returns only a raw string for percents ("20\\%"), thousands separators ("29,\\!322") and answers
    with trailing punctuation ("30^\\circ."), so such golds could otherwise only be matched character for character.
    """
    s = re.sub(r"(\d),\\!(?=\d{3})", r"\1", s)            # 29,\!322,\!216 -> 29322216
    s = s.replace("\\!", "").replace("\\%", "").replace("%", "")
    return s.strip().rstrip(".,;").strip()


def _verify(gold: str, pred: str) -> float:
    """Runs in a pool process, where math_verify's signal timeouts work."""
    from math_verify import LatexExtractionConfig, parse, verify

    gold, pred = normalize(gold), normalize(pred)
    cfg = (LatexExtractionConfig(),)
    g = parse("\\boxed{" + gold + "}", cfg)
    p = parse("\\boxed{" + pred + "}", cfg)
    if not g or not p:
        return 1.0 if pred == gold else 0.0
    return 1.0 if verify(g, p) else 0.0


_last_err_print = [0.0]


def _report(exc):
    """Print unexpected verification errors (rate-limited) instead of silently scoring 0."""
    now = time.time()
    if now - _last_err_print[0] > 60:
        _last_err_print[0] = now
        print(f"[reward_math_verify] verification error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


def is_correct(solution_str: str, ground_truth: str):
    boxed = last_boxed_only_string(solution_str)
    if boxed is None:
        return 0.0, False, ""
    pred = remove_boxed(boxed)
    for attempt in range(2):
        try:
            return _get_pool().submit(_verify, str(ground_truth), pred).result(timeout=TIMEOUT_S), True, pred
        except FuturesTimeoutError:
            return 0.0, True, pred
        except BrokenProcessPool as e:
            _report(e)
            _get_pool(reset=True)
        except Exception as e:
            _report(e)
            return 0.0, True, pred
    return 0.0, True, pred


def _score(solution_str, ground_truth, correct_score, wrong_score):
    acc, has_boxed, pred = is_correct(solution_str, ground_truth)
    return {
        "score": correct_score if acc == 1.0 else wrong_score,
        "acc": acc,
        "has_boxed": 1.0 if has_boxed else 0.0,
        "pred": pred[-200:],
    }


def compute_score(data_source=None, solution_str="", ground_truth="", extra_info=None, **kwargs):
    return _score(solution_str, ground_truth, 1.0, 0.0)


def compute_score_pm1(data_source=None, solution_str="", ground_truth="", extra_info=None, **kwargs):
    return _score(solution_str, ground_truth, 1.0, -1.0)


# verl loads this file with load_extern_object() as an anonymous module ("custom_module_<hash>") that is not in
# sys.modules, so the spawn pool could not pickle _verify by reference and every score silently became 0. Re-bind
# the public functions to the copy imported under the real module name, which pool processes can import because
# spawn children inherit sys.path.
if __name__ != "reward_math_verify":
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.append(_here)
    import reward_math_verify as _real  # noqa: E402

    compute_score = _real.compute_score
    compute_score_pm1 = _real.compute_score_pm1
    is_correct = _real.is_correct
