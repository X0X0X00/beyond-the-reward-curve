"""MATH-500 evaluation of a final model (or the base model) with fixed greedy decoding.

  CUDA_VISIBLE_DEVICES=0 python scripts/eval_math500.py \
      --model     outputs/DAPO/0.6b-dapo-sync-s1/ckpt/global_step_100/actor/huggingface \
      --tokenizer models/Qwen3-0.6B-Base \
      --out       outputs/DAPO/0.6b-dapo-sync-s1/eval_math500

scripts/run_0.6b.sh runs this automatically on the final checkpoint of the core runs (s1/s2/s3), with --max_tokens set
to the run's response limit. Uses the same prompt format (chat template + boxed instruction, from math500.parquet built
by scripts/prepare_math_data.py) and the same reward function (math_verify on the last \\boxed{}) as training and
validation. Writes per-problem generations to <out>/generations.jsonl and accuracy (overall / by level / by subject),
mean response length, clipped responses and generation time to <out>/summary.json.

Also works on the validation set (--data data/math_rl/val.parquet, the 500 fixed validation problems); val rows carry
extra_info {index, level: "Level N", type} instead of MATH-500's {unique_id, level: N, subject}.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reward_math_verify as R  # noqa: E402

DEFAULT_DATA = os.path.join(os.path.dirname(HERE), "data", "math_rl", "math500.parquet")


def row_meta(info):
    """(unique_id, level, subject) for MATH-500 rows (unique_id, int level, subject) and val rows (index,
    'Level N', type). A level that is not a number (e.g. 'Level ?') is kept as a string."""
    lv = str(info.get("level")).split()[-1] if info.get("level") is not None else "?"
    level = int(lv) if lv.isdigit() else lv
    uid = info.get("unique_id", info.get("index"))
    uid = uid.item() if hasattr(uid, "item") else uid
    return uid, level, info.get("subject", info.get("type"))


def main():
    ap = argparse.ArgumentParser(description="MATH-500 (or val) accuracy of one model, greedy decoding")
    ap.add_argument("--model", required=True, help="HF model dir, e.g. <run>/ckpt/global_step_100/actor/huggingface")
    ap.add_argument("--tokenizer", default=None, help="defaults to --model")
    ap.add_argument("--data", default=DEFAULT_DATA, help="default: <repo>/data/math_rl/math500.parquet")
    ap.add_argument("--out", required=True, help="output dir for generations.jsonl and summary.json")
    ap.add_argument("--max_tokens", type=int, default=2048, help="match the run's response limit")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    df = pd.read_parquet(args.data)
    prompts = [tok.apply_chat_template(list(p), add_generation_prompt=True, tokenize=False) for p in df["prompt"]]

    llm = LLM(args.model, tokenizer=args.tokenizer or args.model, gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=1024 + args.max_tokens, seed=0)
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens, seed=0)
    t0 = time.time()
    outs = llm.generate(prompts, params)
    gen_s = time.time() - t0

    by_level, by_subject = defaultdict(list), defaultdict(list)
    n_tokens, n_clipped, correct = 0, 0, []
    with open(os.path.join(args.out, "generations.jsonl"), "w") as f:
        for (_, row), out in zip(df.iterrows(), outs, strict=True):
            text = out.outputs[0].text
            ntok = len(out.outputs[0].token_ids)
            gt = row["reward_model"]["ground_truth"]
            r = R.compute_score(solution_str=text, ground_truth=gt)
            uid, level, subject = row_meta(row["extra_info"])
            correct.append(r["acc"])
            by_level[level].append(r["acc"])
            by_subject[subject].append(r["acc"])
            n_tokens += ntok
            n_clipped += ntok >= args.max_tokens
            f.write(json.dumps({"unique_id": uid, "level": level, "subject": subject,
                                "ground_truth": gt, "pred": r["pred"], "acc": r["acc"], "has_boxed": r["has_boxed"],
                                "response_tokens": ntok, "response": text}) + "\n")

    summary = {
        "model": args.model,
        "data": args.data,
        "n": len(correct),
        "accuracy": sum(correct) / len(correct),
        "by_level": {k: sum(v) / len(v) for k, v in sorted(by_level.items(), key=lambda kv: str(kv[0]))},
        "by_subject": {k: sum(v) / len(v) for k, v in sorted(by_subject.items())},
        "decoding": {"temperature": 0.0, "max_tokens": args.max_tokens},
        "mean_response_tokens": n_tokens / len(correct),
        "clipped_responses": int(n_clipped),
        "generation_seconds": round(gen_s, 1),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
