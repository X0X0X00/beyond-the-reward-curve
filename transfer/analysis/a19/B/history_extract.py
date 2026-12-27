"""Extract complete historical summaries once per run, CPU only.

Usage: python -B history_extract.py manifest.json outdir
The cache is only used to reproduce historical reruns, never the new experiment.
"""
from pathlib import Path
import sys
import json
import math
from statistics import mean
import raw


def extract(row, tokenizer):
    folder = Path(row["path"])
    table = raw.metrics(folder)
    record = dict(greedy={}, training={})
    prompts = None
    for step in raw.STEPS:
        lengths = raw.validation(folder, step, tokenizer)
        if prompts is None:
            prompts = set(lengths)
        if prompts != set(lengths):
            raise ValueError("Inconsistent historical validations")
        record["greedy"][step] = dict(length=mean(lengths.values()),
                                      clipped=mean(l >= raw.CAP for l in lengths.values()))
    for j in range(1, 51):
        info = raw.rollout(folder, j, tokenizer)
        info["length"] = table[j]["response_length/mean"]
        info["exact_n"] = table[j]["dapo/clipped_responses_accepted"]
        record["training"][j] = info
    return record


def cache_dir(outdir):
    return Path(outdir) / "history_cache_B"


def populate(manifest, outdir):
    base = cache_dir(outdir)
    base.mkdir(parents=True, exist_ok=True)
    tokenizer = None
    for i, row in enumerate(manifest["runs"], 1):
        if row["design"] != "H" or not row["valid"]:
            raise ValueError("Dedicated historical manifest required")
        dest = base / (row["id"] + ".json")
        if dest.is_file():
            continue
        if tokenizer is None:
            tokenizer = raw.load_tokenizer(manifest["tokenizer"])
        data = extract(row, tokenizer)
        tmp = dest.with_suffix(".part")
        tmp.write_text(json.dumps(data, allow_nan=False))
        tmp.replace(dest)
        print(f"Historical cache {i} complete", flush=True)


if __name__ == "__main__":
    populate(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])
