"""Analyst B. Raw-file readers. No answer text or prompt identifiers leave memory."""
import json
import math
import os
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev

CAP = 4064
STEPS = (10, 20, 30, 40, 50)
WINDOWS = ((1, 10), (11, 20), (21, 50))
TIMES = ((3, 10), (11, 20), (21, 50), (41, 50))


def load_tokenizer(local_path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if not Path(local_path).is_dir():
        raise FileNotFoundError("Missing local tokenizer")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        local_path, local_files_only=True, trust_remote_code=False
    )


def read_lines(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def count_tokens(tokenizer, data):
    # Count token ids directly, without padding, special additions, or truncation.
    n = []
    for start in range(0, len(data), 128):
        texts = [row["output"] for row in data[start:start + 128]]
        batch = tokenizer(texts, add_special_tokens=False, truncation=False,
                          padding=False, return_attention_mask=False)
        n.extend(map(len, batch["input_ids"]))
    if len(n) != len(data):
        raise ValueError("Tokenizer output count mismatch")
    return n


def validation(path, step, tokenizer):
    rows = read_lines(path / "val_generations" / f"{step}.jsonl")
    lengths = dict(zip((r["input"] for r in rows), count_tokens(tokenizer, rows)))
    if len(rows) != 500 or len(lengths) != 500:
        raise ValueError("Validation failed after blind audit")
    return lengths


def group_values(group):
    # Each pair is (length, score). A tied group contributes zero, not missing.
    if len(group) != 8:
        raise ValueError("Expected eight responses per uid")
    lengths, scores = zip(*group)
    if not all(math.isfinite(x) for x in scores):
        raise ValueError("Invalid group score")
    if min(scores) == max(scores):
        return 0., 0., 1
    s_mean, l_mean = mean(scores), mean(lengths)
    denom = stdev(scores) + 1e-6
    adv = [(s - s_mean) / denom for s in scores]
    c = mean((l - l_mean) * a for l, a in zip(lengths, adv))
    upper = [i for i, length in enumerate(lengths) if length >= CAP]
    lower = [i for i, length in enumerate(lengths) if length < CAP]
    b = 0.
    if upper and lower:
        def gap(values):
            return mean(values[i] for i in upper) - mean(values[i] for i in lower)
        q = len(upper) / len(group)
        b = q * (1 - q) * gap(lengths) * gap(adv)
    return c, b, 0


def rollout(path, step, tokenizer):
    raw = read_lines(path / "rollouts" / f"{step}.jsonl")
    tokens = count_tokens(tokenizer, raw)
    groups = defaultdict(list)
    for row, length in zip(raw, tokens):
        groups[row["uid"]].append((length, row["score"]))
    if len(groups) != 128:
        raise ValueError("Expected 128 groups in each step")
    c, b, zero = zip(*(group_values(g) for g in groups.values()))
    return dict(c=mean(c), b=mean(b), zero=mean(zero), retok=mean(tokens),
                clipped=mean(x >= CAP for x in tokens))


def metrics(path):
    file, = path.glob("metrics.*.jsonl")
    rows = read_lines(file)
    table = {x["step"]: x["data"] for x in rows}
    if len(rows) != 50 or set(table) != set(range(1, 51)):
        raise ValueError("Metric steps changed after audit")
    return table


def positive(x):
    return x is not None and math.isfinite(x) and x > 0


def log_or_none(x):
    return math.log(x) if positive(x) else None


def clip_share(table, first, last):
    values = [table[j].get("dapo/clipped_responses_accepted") for j in range(first, last + 1)]
    if any(x is None or not math.isfinite(x) for x in values):
        return None
    return sum(values) / (1024 * len(values))


def training(table, first, last):
    values = [table[j].get("response_length/mean") for j in range(first, last + 1)]
    if not all(map(positive, values)):
        return None, None
    return mean(map(math.log, values)), math.log(mean(values))


def seconds(table, first, last, save_freq):
    samples = []
    for j in range(first, last + 1):
        m = table[j]
        total = m.get("timing_s/step")
        save = m.get("timing_s/save_checkpoint", None if j % save_freq == 0 else 0.)
        if total is None or save is None or not positive(total - save):
            return None
        samples.append(total - save)
    return mean(samples)


def common(logical_group, expected):
    # Mapping of run IDs to {input: length}. Prompts may be in any order.
    if len(logical_group) != expected:
        return None, {}
    prompts = [set(row) for row in logical_group.values()]
    if any(q != prompts[0] for q in prompts):
        raise ValueError("Prompt set changed after audit")
    good = set.intersection(*({q for q, n in row.items() if n < CAP}
                              for row in logical_group.values()))
    if len(good) < 50:
        return len(good), {}
    return len(good), {i: log_or_none(mean(row[q] for q in good))
                       for i, row in logical_group.items()}
