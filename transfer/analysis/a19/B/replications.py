"""Fixed-cell R/S estimates and frozen sensitivities for Amendment 19."""
from itertools import product
from math import log
from statistics import mean
from fit import (CELLS, SEEDS, SQUARES, m, ci, sign, linear, collect, pool, spread, Square)

SUBSETS = {"all": SEEDS, "s2": (2,), "s3": (3,)}
BLOCKS = tuple(product(SQUARES, SEEDS))


def inference(d, se, df):
    lo, hi = ci(d, se, df) or (None, None)
    return dict(mean=d, se=se, df=df, lo=lo, hi=hi)


def square_models(rows, key):
    result = {}
    for q in SQUARES:
        model = Square([r for r in rows if r["square"] == q], key)
        result[f"q{q}"] = {k: inference(*model.arms(seeds)) for k, seeds in SUBSETS.items()}
    return result


def means_analysis(cells, notes, require_all=False):
    out = {k: inference(*linear(cells, seeds)) for k, seeds in SUBSETS.items()}
    for q in SQUARES:
        out[f"q{q}"] = inference(*linear(cells, squares=(q,), variance_squares=(q,)))
    notes["counts"] = {f"q{q}s{s}{a}": len(cells[q,s,a]) for q, s, a in CELLS}
    notes["cells"] = {}
    for q, s in BLOCKS:
        tag = f"q{q}s{s}"
        value = inference(*linear(cells, seeds=(s,), squares=(q,)))
        out[tag] = value["mean"]
        notes["cells"][tag] = value
    if require_all and any(out[f"q{q}s{s}"] is None for q, s in BLOCKS):
        for k in (*SUBSETS, "q1", "q2"):
            out[k] = inference(None, None, None)
        notes["reason"] = "At least one eight-run natural-ending intersection unavailable"
    elif not all(cells.values()):
        notes["reason"] = "Empty cells prevent all contrasts requiring those cells"
    elif out["all"]["df"] == 0:
        notes["reason"] = "No residual degrees of freedom"
    return out


def reading(info):
    def compare(key, h=0.):
        item = info[key]
        return sign([item["lo"], item["hi"]], h) if item["lo"] is not None else None
    return dict(all=compare("all"), s2=compare("s2"), s3=compare("s3"),
                h1344=compare("s2", log(1.344)), h151=compare("s2", log(1.51)))


def misclassification(raw, alternative):
    return {k: dict(primary=v, other=alternative[k]) for k, v in raw.items() if v != alternative[k]}


def scenarios(cells, raw):
    missing = {k: 4-len(x) for k, x in cells.items() if len(x) < 4}
    if not missing:
        return []
    if 4 in missing.values():
        return {"reason": "Bounded sensitivity unavailable with an empty cell"}
    output = []
    for jvals in product(*(range(n+1) for n in missing.values())):
        filled = dict(cells)
        order = {}
        for c, j in zip(missing, jvals):
            order["q%ds%d%s" % c] = j
            mu = mean(cells[c])
            filled[c] = cells[c] + [mu+m]*j + [mu-m]*(missing[c]-j)
        main = means_analysis(filled, {})
        read = reading(main)
        output.append(dict(nplus=order, main=main, reading=read, variance=pool(filled, CELLS)[0],
                           changes=misclassification(raw, read)))
    return output


def flag_early(cells):
    values = {}
    for q, s in BLOCKS:
        r, base = [mean(cells[q,s,a]) if cells[q,s,a] else None for a in ("R", "S")]
        ratio = r / base if base and r is not None else None
        values[f"q{q}s{s}"] = dict(R=r, S=base, ratio=ratio,
                                   flag=ratio is not None and ratio > .35)
    return values


def primary(rows, omit=False):
    subset = [r for r in rows if not (omit and r["a2"])]
    cells = collect(subset, "y")
    notes = {}
    main = means_analysis(cells, notes)
    het = {k: inference(*linear(cells, seeds=seeds, welch=True)) for k, seeds in SUBSETS.items()}
    ols = square_models(subset, "y")
    info, ratio, limits = spread(cells)
    low, high = limits or (None, None)
    dispersion = dict(R=info["R"][0], S=info["S"][0], ratio=ratio, lo=low, hi=high,
                      dfR=info["R"][1], dfS=info["S"][1])
    flags = flag_early(collect(subset, "early"))
    read = reading(main)
    notes["reading"] = {k: reading(value) for k, value in dict(hetero=het, **ols).items()}
    notes["changes"] = {k: misclassification(read, value) for k, value in notes["reading"].items()}
    notes["dispersion_sign"] = sign(limits, 1.)
    if not omit:
        notes["bounded_missing"] = scenarios(cells, read)
    for name, a, b in (("opposite_squares", "q1", "q2"), ("opposite_seeds", "s2", "s3")):
        left, right = main[a]["mean"], main[b]["mean"]
        notes[name] = left*right < 0 if None not in (left, right) else None
    if limits is None:
        notes["dispersion_reason"] = "Missing arm df or zero S spread"
    if any(x["ratio"] is None for x in flags.values()):
        notes["early_reason"] = "Missing cell or zero S clip share"
    if any(x["lo"] is None for x in het.values()):
        notes["welch_reason"] = "Empty cell, zero denominator or inadequate within-group df"
    if any(x["lo"] is None for block in ols.values() for x in block.values()):
        notes["latin_reason"] = "Insufficient residual df or contrast outside estimable row space"
    return dict(main=main, hetero=het, latin=ols, sd=dispersion, early=flags, reading=read), notes


def timing(rows, key, omit):
    subset = [r for r in rows if not (omit and r["a2"])]
    info, _, _ = spread(collect(subset, key))
    return dict(square_models(subset, key), sdS=info["S"][0])
