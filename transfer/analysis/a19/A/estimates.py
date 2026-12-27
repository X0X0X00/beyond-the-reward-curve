"""Contrast machinery for A19, independent implementation A."""

from functools import lru_cache
from math import fsum, log, sqrt
from itertools import product

import numpy as np
from scipy.stats import f, t
from scipy.linalg import svd

from extract import avg

M, SMALL_M, SW = .334, .236, .1085
LOWER, UPPER = log(.95), log(1.05)
SEEDS = (2, 3)
SQUARES = (1, 2)
ARMS = ("R", "S")
CELLS = tuple(product(SQUARES, SEEDS, ARMS))


@lru_cache(maxsize=512)
def critical(df, confidence):
    return float(t.ppf((1 + confidence) / 2, df))


def interval(d, se, df, conf=.95):
    if d is None or se is None or df is None or df <= 0:
        return None
    half = se * critical(df, conf)
    return [d - half, d + half]


def variance(series):
    center = avg(series)
    return fsum((v - center)**2 for v in series) / (len(series)-1) if len(series) > 1 else None


def within(samples):
    """Pooled SD and residual df from nonempty cells."""
    df = sum(len(x) - 1 for x in samples if x)
    if df == 0:
        return None, df
    rss = []
    for values in samples:
        center = avg(values)
        rss.extend((v - center)**2 for v in values)
    return sqrt(fsum(rss) / df), df


def sd_ratio(numerator, denominator):
    num, df1 = numerator
    den, df2 = denominator
    if not den or num is None:
        return None, None
    ratio = num / den
    return ratio, [ratio / sqrt(f.ppf(p, df1, df2)) for p in (.975, .025)]


def pooled(cells, squares=SQUARES, seeds=SEEDS, unequal=False):
    """Weights fixed by the design. Zero residual df is distinct from zero variance."""
    keys = tuple(product(squares, seeds, ARMS))
    if any(not cells[key] for key in keys):
        return None, None, None, "empty cell"
    divisor = len(squares) * len(seeds)
    est = fsum((1 if key[2] == "R" else -1) * avg(cells[key]) for key in keys) / divisor
    if not unequal:
        sd, df = within([cells[q, s, a] for q, s, a in CELLS if q in squares])
        if sd is None:
            return est, None, df, "no residual degrees of freedom"
        se = sd * sqrt(fsum(1 / len(cells[k]) for k in keys)) / divisor
        return est, se, df, None
    terms = []
    for s, a in product(seeds, ARMS):
        samples = [cells[q, s, a] for q in squares]
        sd, df = within(samples)
        if sd is None:
            return est, None, None, "group has no residual degrees of freedom"
        component = (sd / divisor)**2 * fsum(1/len(x) for x in samples)
        if component > 0:
            terms.append((component, df))
    numerator = fsum(a for a, df in terms)
    denominator = fsum(a*a/df for a, df in terms)
    if not denominator:
        return est, None, None, "undefined Welch degrees of freedom (all variances zero)"
    return est, sqrt(numerator), numerator**2/denominator, None


def design(runs):
    """Four cell intercepts plus wave and logical-slot indicators."""
    rows = []
    for r in runs:
        wave = (r["wave"] - 1) % 4
        slot = r["slot"]
        j = r["seed"] - 2 + (0 if r["arm"] == "S" else 2)
        rows.append([j == i for i in range(4)] +
                    [wave == i for i in range(1, 4)] +
                    [slot == i for i in range(1, 4)])
    return np.array(rows, dtype=float).reshape(-1, 10)


def latin(runs, y):
    X = design(runs)
    n = len(X)
    # Use the same numerical rank for the model and its generalized inverse.
    # The explicit contraction also avoids platform-specific BLAS matmul flags.
    u, singular, vt = svd(X, full_matrices=False)
    threshold = max(X.shape) * np.finfo(float).eps * singular[0] if n else 0.
    rank = int(np.count_nonzero(singular > threshold))
    df = n - rank
    pinv = np.einsum("ki,jk,k->ij", vt[:rank], u[:,:rank], 1. / singular[:rank])
    coef = pinv @ np.asarray(y, dtype=float)
    residual = y - X @ coef
    sd = sqrt(residual @ residual / df) if df > 0 else None
    contrasts = {}
    for key, weight in (("s2", [1., 0.]), ("s3", [0., 1.]), ("all", [.5, .5])):
        L = np.array([-weight[0], -weight[1], *weight, *([0.] * 6)])
        if not np.allclose((L @ pinv) @ X, L, atol=1e-11, rtol=0):
            contrasts[key] = None, None, df, "contrast outside row space"
        elif df <= 0:
            contrasts[key] = None, None, df, "no residual degrees of freedom"
        else:
            contrasts[key] = float(L @ coef), float(sd * np.linalg.norm(L @ pinv)), df, None
    return contrasts, rank, df, sd, coef, residual
