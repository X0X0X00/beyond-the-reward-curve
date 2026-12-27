"""Phase-separated execution for new design manifests. Aggregate output only."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import raw
import paired
import replications as rs
from fit import collect


SECONDARY = ("greedy_trunc", "untruncated", "intersection", "lnL304050",
             "train_trunc", "train1_10", "train11_20", "train21_50")


def primary(row, path, table, tokenizer):
    row["L50"] = mean(raw.validation(path, 50, tokenizer).values())
    row["y"] = raw.log_or_none(row["L50"])
    row["early"] = raw.clip_share(table, 1, 10)
    if row["design"] == "SK":
        row["C"] = None
        if row["c_valid"]:
            values = [raw.rollout(path, j, tokenizer)["c"] for j in range(1, 11)]
            row["C"] = mean(values)


def secondary(row, path, table, tokenizer, all_prompts):
    final = raw.validation(path, 50, tokenizer)
    all_prompts[row["id"]] = final
    natural = [length for length in final.values() if length < raw.CAP]
    row["greedy_trunc"] = (len(final) - len(natural)) / len(final)
    row["untruncated"] = raw.log_or_none(mean(natural)) if natural else None
    later = [mean(raw.validation(path, u, tokenizer).values()) for u in (30, 40)]
    logs = list(map(raw.log_or_none, later + [mean(final.values())]))
    row["lnL304050"] = mean(logs) if None not in logs else None
    row["train_trunc"] = raw.clip_share(table, 41, 50)
    for a, b in raw.WINDOWS:
        row[f"train{a}_{b}"] = raw.training(table, a, b)[0]


def timing(row, table):
    for a, b in raw.TIMES:
        tag = f"{a}_{b}"
        row[tag] = raw.seconds(table, a, b, row["save_freq"])
        row["log_" + tag] = raw.log_or_none(row[tag])


def intersect(rows, answers):
    group = defaultdict(list)
    for row in rows:
        label = (f"sk{row['seed']}" if row["design"] == "SK"
                 else f"q{row['square']}s{row['seed']}")
        group[label].append(row)
    counts = {}
    for key, members in group.items():
        present = {r["id"]: answers[r["id"]] for r in members if r["id"] in answers}
        n, values = raw.common(present, 2 if key.startswith("sk") else 8)
        counts[key] = n
        for row in members:
            row["intersection"] = values.get(row["id"])
    return counts


def extract(rows, tokenizer, phase):
    answers = {}
    notes = {}
    for row in rows:
        if row["valid"]:
            path = Path(row["path"])
            table = raw.metrics(path)
            if phase == "primary":
                primary(row, path, table, tokenizer)
            elif phase == "secondary":
                secondary(row, path, table, tokenizer, answers)
            elif phase == "timing":
                timing(row, table)
            else:
                raise ValueError("Unknown phase")
    if phase == "secondary":
        notes["intersection_n"] = intersect(rows, answers)
        notes["null_rules"] = ("An incomplete design group or fewer than 50 joint natural endings "
                               "makes its intersection unavailable. Other unavailable values reflect "
                               "missing measurements, no natural answers or nonpositive log inputs.")
    if phase == "timing":
        notes["null_rules"] = ("A missing step/checkpoint duration or nonpositive adjusted step "
                               "invalidates that window. OLS requires estimability and positive df.")
    return notes


def summarize(rows, phase, notes):
    sk = paired.indexed([r for r in rows if r["design"] == "SK"])
    repetitions = [r for r in rows if r["design"] == "RS"]
    result = {}
    if phase == "primary":
        keys = ("L50", "y", "early", "C")
        result["sk"], notes["sk"] = paired.primary(sk)
        for name, omit in (("rs", False), ("rs_no_a2", True)):
            result[name], notes[name] = rs.primary(repetitions, omit)
        notes["a2_changes"] = rs.misclassification(result["rs"]["reading"], result["rs_no_a2"]["reading"])
    elif phase == "secondary":
        keys = SECONDARY
        for key in keys:
            data = collect(repetitions, key)
            notes[key] = {}
            result[key] = dict(sk=paired.secondary(sk, key),
                               rs=rs.means_analysis(data, notes[key], require_all=key=="intersection"))
    elif phase == "timing":
        keys = [f"{a}_{b}" for a, b in raw.TIMES]
        for key in keys:
            result[key] = paired.timing(sk, key)
            result[key]["rs"] = rs.timing(repetitions, "log_"+key, omit=False)
            result[key]["rs_no_a2"] = rs.timing(repetitions, "log_"+key, omit=True)
    else:
        raise ValueError("Unknown phase")
    notes["aggregate_per_run"] = {r["id"]: {k: r[k] for k in keys if k in r} for r in rows}
    notes["missing_design_positions"] = [r["id"] for r in rows if not r["valid"]]
    return result, notes


def study(manifest, phase):
    rows = [dict(r) for r in manifest["runs"]]
    if len(rows) != 72 or len({r["id"] for r in rows}) != 72:
        raise ValueError("Expected exactly 72 design positions")
    design = [r for r in rows if r["design"] == "RS"]
    if sorted((r["wave"], r["slot"]) for r in design) != [(w, j) for w in range(1, 9) for j in range(4)]:
        raise ValueError("RS design positions not unique or incomplete")
    for r in design:
        if r["square"] != 1 + (r["wave"]-1)//4:
            raise ValueError("Unexpected square code")
        if r["valid"] and r["a2"] != ((r["wave"], r["slot"]) == (6, 3)):
            raise ValueError("Replacement must occupy design position wave 6 slot 3")
    tokenizer = None if phase == "timing" else raw.load_tokenizer(manifest["tokenizer"])
    notes = extract(rows, tokenizer, phase)
    return summarize(rows, phase, notes)
