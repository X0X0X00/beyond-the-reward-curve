"""Build the shared MATH RL data used by every algorithm (DAPO / GRPO / PPO).

Design: split MATH's 7.5K training problems into 7K train + 500 fixed validation
problems; evaluate final core models on MATH-500; score with math_verify on boxed answers.
Problems without a recoverable gold answer or whose prompt exceeds 1024 tokens (chat template
applied, Qwen3 tokenizer) are excluded before the split, so val has exactly 500 usable problems.

Inputs (Hugging Face datasets, e.g. `hf download <repo> --repo-type dataset --local-dir data/<name>`):
  DigitalLearningGmbH/MATH-lighteval  -> data/MATH-lighteval/data/train-00000-of-00001.parquet   (--math_train)
  HuggingFaceH4/MATH-500              -> data/MATH-500/test.jsonl                                 (--math500)
  Qwen/Qwen3-0.6B-Base tokenizer (all Qwen3 sizes share it)                                       (--tokenizer)

  python scripts/prepare_math_data.py          # defaults are relative to the repository root

Outputs (in --out, default data/math_rl):
  train.parquet    6990 rows   (7500 - 7 over-limit prompts - 500 val - 2 empty golds - 1 twin of a val problem)
  val.parquet       500 rows   (fixed validation set, validated at updates 50/100)
  math500.parquet   500 rows   (final evaluation of core models)
  split.json       which MATH-train row indices went to train/val, plus the seed

Every row follows verl's RLHFDataset schema: data_source, prompt (chat messages),
ability, reward_model.ground_truth, extra_info.
"""

import argparse
import json
import os
import random
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from reward_math_verify import last_boxed_only_string, remove_boxed  # noqa: E402  (same extraction as the reward)

INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."

# Problems whose solution boxes several answers that the question asks for together ("find all", "separated by
# commas/semicolons"); the last box alone would be a partial gold. Reviewed by hand against each problem statement.
GOLD_OVERRIDES = {
    334: "(-2,18); (8,38)",
    504: "(-2, 23); (0, 1)",
    3460: "2x+1, -2x-1",
    3694: "\\frac{1}{3}, -\\frac{5}{2}",
    3997: "1, 9",
    6780: "12, 18",
    6816: "5, -3",
    6843: "30^\\circ, 150^\\circ",
    6922: "60^\\circ, 45^\\circ, 75^\\circ",
    7225: "4, -4",
    7321: "30^\\circ, 75^\\circ, 75^\\circ",
    7414: "\\frac{3}{2}, -3",
}


def norm_problem(t: str) -> str:
    """Loose text key for duplicate detection (case, whitespace, $ . , ignored)."""
    return "".join(ch for ch in t.lower() if not ch.isspace() and ch not in "$.,")


def make_row(problem, answer, source, split, index, extra=None):
    info = {"split": split, "index": index}
    info.update(extra or {})
    return {
        "data_source": source,
        "prompt": [{"role": "user", "content": f"{problem} {INSTRUCTION}"}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": info,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--math_train", default=os.path.join(REPO, "data/MATH-lighteval/data/train-00000-of-00001.parquet"))
    ap.add_argument("--math500", default=os.path.join(REPO, "data/MATH-500/test.jsonl"))
    ap.add_argument("--tokenizer", default=os.path.join(REPO, "models/Qwen3-0.6B-Base"))
    ap.add_argument("--out", default=os.path.join(REPO, "data/math_rl"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--max_prompt_tokens", type=int, default=1024)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train_src = pd.read_parquet(args.math_train)
    assert len(train_src) == 7500, len(train_src)
    answers = []
    for sol in train_src["solution"]:
        boxed = last_boxed_only_string(sol)
        answers.append(remove_boxed(boxed) if boxed else None)
    train_src["answer"] = answers
    for i, gold in GOLD_OVERRIDES.items():
        train_src.at[i, "answer"] = gold
    n_missing = int(train_src["answer"].isna().sum())

    # Prompt length under the chat template the trainer applies; prompts are capped at 1K tokens.
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def n_tokens(prompt_messages):
        text = tok.apply_chat_template(prompt_messages, add_generation_prompt=True, tokenize=False)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def user_msg(problem):
        return [{"role": "user", "content": f"{problem} {INSTRUCTION}"}]

    train_src["prompt_tokens"] = [n_tokens(user_msg(p)) for p in train_src["problem"]]
    usable = train_src["answer"].notna() & (train_src["prompt_tokens"] <= args.max_prompt_tokens)
    excluded = {
        "no_gold_answer": train_src.index[train_src["answer"].isna()].tolist(),
        "prompt_over_limit": train_src.index[train_src["prompt_tokens"] > args.max_prompt_tokens].tolist(),
    }

    # Split only usable problems so the validation set is exactly n_val scorable, in-limit problems.
    idx = train_src.index[usable].tolist()
    random.Random(args.seed).shuffle(idx)
    val_idx = sorted(idx[: args.n_val])
    train_idx = sorted(idx[args.n_val :])

    # Train-only removals after the shuffle, so the validation split does not move:
    #  - empty gold ("\\boxed{}" in the source solution; unscorable)
    #  - train twins of validation problems (same text up to whitespace/punctuation)
    empty_gold = [i for i in train_idx if not str(train_src.at[i, "answer"]).strip()]
    val_keys = {norm_problem(train_src.at[i, "problem"]): i for i in val_idx}
    val_twins = [i for i in train_idx if norm_problem(train_src.at[i, "problem"]) in val_keys]
    drop = set(empty_gold) | set(val_twins)
    train_idx = [i for i in train_idx if i not in drop]
    excluded["empty_gold_post_split"] = empty_gold
    excluded["train_twin_of_val_post_split"] = {i: val_keys[norm_problem(train_src.at[i, "problem"])] for i in val_twins}

    def rows(indices, split):
        return [make_row(train_src.at[i, "problem"], train_src.at[i, "answer"], "math_rl/MATH", split, int(i),
                         {"level": train_src.at[i, "level"], "type": train_src.at[i, "type"]})
                for i in indices]

    train_rows, val_rows = rows(train_idx, "train"), rows(val_idx, "val")

    m500 = pd.read_json(args.math500, lines=True)
    assert len(m500) == 500, len(m500)
    m500_rows = [make_row(r["problem"], str(r["answer"]), "math_rl/MATH-500", "test", i,
                          {"unique_id": r["unique_id"], "level": int(r["level"]), "subject": r["subject"]})
                 for i, r in m500.iterrows()]
    m500_tokens = [n_tokens(r["prompt"]) for r in m500_rows]

    # MATH-500 comes from the MATH test split; make sure none of it leaked into train/val.
    train_problems = set(train_src["problem"])
    overlap = int(sum(p in train_problems for p in m500["problem"]))

    for name, rs in [("train", train_rows), ("val", val_rows), ("math500", m500_rows)]:
        pd.DataFrame(rs).to_parquet(os.path.join(args.out, f"{name}.parquet"))

    summary = {
        "seed": args.seed,
        "instruction": INSTRUCTION,
        "tokenizer": args.tokenizer,
        "max_prompt_tokens": args.max_prompt_tokens,
        "math_train_rows": len(train_src),
        "excluded_math_train_indices": excluded,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_math500": len(m500_rows),
        "math500_overlap_with_math_train": overlap,
        "gold_overrides": GOLD_OVERRIDES,
        "prompt_tokens_max": {"train": int(train_src.loc[train_idx, "prompt_tokens"].max()),
                              "val": int(train_src.loc[val_idx, "prompt_tokens"].max()),
                              "math500": max(m500_tokens)},
        "math500_prompts_over_limit": int(sum(x > args.max_prompt_tokens for x in m500_tokens)),
        "val_indices": val_idx,
        "train_indices": train_idx,
    }
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_indices")}, indent=1))


if __name__ == "__main__":
    main()
