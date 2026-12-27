"""Independent analyst A. CLI: run.py MANIFEST OUTDIR PHASE."""

import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RAYON_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from math import fsum
from extract import answers, avg, extract, lines, ln, load_metrics, rollout


def extract_phase(row,phase,tokenizer):
    if phase != "primary":
        return extract(row,phase,tokenizer)
    root = Path(row["path"])
    metrics = load_metrics(root)
    # Keep §4 and §5 calculations outside the principal phase.
    length = avg(answers(root, tokenizer, 50).values())
    nclip = fsum(metrics[u]["dapo/clipped_responses_accepted"] for u in range(1,11))
    c = None
    if row["design"] == "SK" and row["c_valid"]:
        c = avg(rollout(lines(root / "rollouts" / f"{u}.jsonl"), tokenizer)["C"]
                for u in range(1, 11))
    return dict(L50=length, y=ln(length), E=nclip / 10240, C=c)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def tokenizer_for(manifest):
    from transformers import AutoTokenizer
    root = Path(manifest["tokenizer"])
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("Require explicit local tokenizer directory")
    return AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)


def load_runs(manifest, phase):
    history = phase == "history"
    rows = [r for r in manifest["runs"] if (r["design"] == "H") == history]
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate design IDs")
    if history and (len(rows) != 16 or not all(r["valid"] for r in rows)):
        raise ValueError("Historical check requires all sixteen audited runs")
    if not history and len(rows) != 72:
        raise ValueError("Expected all 72 positions in the audited manifest")
    tokenizer = tokenizer_for(manifest) if phase != "timing" else None
    result = {}
    for i, row in enumerate(rows):
        if row["valid"] or (row["design"] == "RS" and row.get("hardware_only_exclusion")):
            result[row["id"]] = extract_phase(row, phase, tokenizer)
        print(f"{phase} {i+1}/{len(rows)}", file=sys.stderr, flush=True)
    return rows, result


def main(filename, directory, phase, flag=None):
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    if phase == "simulate":
        from simulations import run_tests
        obj = run_tests()
    elif phase in ("history", "primary", "secondary", "timing"):
        manifest = json.loads(Path(filename).read_text())
        if phase == "history" and flag == "--cache":
            rows = [r for r in manifest["runs"] if r["design"] == "H"]
            data = json.loads((folder / "historical_extraction.json").read_text())
        else:
            rows, data = load_runs(manifest, phase)
        if phase == "history":
            if flag != "--cache":
                save(folder / "historical_extraction.json", data)
            from history import historical
            obj = historical(rows, data)
        else:
            from reporting import analyze
            obj, details = analyze(rows, data, phase)
            save(folder / (phase + "_details.json"), details)
    else:
        raise ValueError("Unknown phase")
    save(folder / (phase + ".json"), obj)


if __name__ == "__main__":
    main(*sys.argv[1:])
