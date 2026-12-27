"""Statistical primitives for the two designs, independent implementation B."""
import math
from itertools import product
from statistics import mean, stdev
from functools import lru_cache

import numpy as np
from scipy.stats import t, f

SEEDS = (2, 3)
SQUARES = (1, 2)
CELLS = tuple(product(SQUARES, SEEDS, ("S", "R")))
LOW, HIGH = math.log(.95), math.log(1.05)
M, m = .334, .236


@lru_cache(None)
def crit(df, coverage):
    return float(t.isf((1 - coverage) / 2, df))


def ci(d, se, df, coverage=.95):
    if d is None or se is None or df is None or df <= 0:
        return None
    delta = crit(df, coverage) * se
    return [d - delta, d + delta]


def bounds_ci(ratio, df_num, df_den):
    if ratio is None or df_num <= 0 or df_den <= 0:
        return None
    return [ratio / math.sqrt(f.ppf(p, df_num, df_den)) for p in (.975, .025)]


def sign(interval, value=0.):
    if interval is None:
        return None
    if interval[0] > value:
        return 1
    if interval[1] < value:
        return -1
    return 0


def within(interval):
    return None if interval is None else LOW <= interval[0] <= interval[1] <= HIGH


def test_sk(ci90, ci95, no_shift):
    if ci90 is None or ci95 is None:
        return None
    if ci95[1] < LOW or ci95[0] > HIGH:
        return "material"
    if within(ci90):
        if sign(ci95) != 0:
            return "small"
        if no_shift is True:
            return "equal"
    return "unresolved"


def pair_stats(values):
    n = len(values)
    v = mean(values) if n else None
    sd = stdev(values) if n > 1 else None
    return v, sd, sd / math.sqrt(n) if sd is not None else None, n - 1 if n else None


def cell_index(row):
    return row["square"], row["seed"], row["arm"]


def collect(rows, key):
    cells = {i: [] for i in CELLS}
    for row in rows:
        if row.get(key) is not None:
            cells[cell_index(row)].append(row[key])
    return cells


def pool(cells, indices):
    # Empty cells contribute zero df. Singletons have zero SS.
    ss = []
    df = 0
    for index in indices:
        values = cells[index]
        if values:
            center = mean(values)
            ss.extend((v - center) ** 2 for v in values)
            df += len(values) - 1
    return (math.fsum(ss) / df if df else None), df


def linear(cells, seeds=SEEDS, squares=SQUARES, variance_squares=SQUARES, welch=False):
    """Return theta, SE and df. Weights are defined by design, not sample size."""
    weights = {(q, s, a): k / (len(squares) * len(seeds))
               for q, s in product(squares, seeds) for a, k in (("S", -1), ("R", 1))}
    if any(not cells[c] for c in weights):
        return None, None, None
    theta = math.fsum(w * mean(cells[c]) for c, w in weights.items())
    precision_terms = {c: w * w / len(cells[c]) for c, w in weights.items()}
    if not welch:
        v, df = pool(cells, [c for c in CELLS if c[0] in variance_squares])
        return theta, math.sqrt(v * sum(precision_terms.values())) if df else None, df
    variance = denom = 0.
    for seed, arm in product(seeds, ("S", "R")):
        group = [(q, seed, arm) for q in SQUARES]
        v, df = pool(cells, group)
        if df <= 0:
            return theta, None, None
        term = v * math.fsum(precision_terms.get(c, 0.) for c in group)
        if term > 0:
            variance += term
            denom += term ** 2 / df
    if denom == 0:
        return theta, math.sqrt(variance), None
    return theta, math.sqrt(variance), variance ** 2 / denom


def spread(cells):
    info = {}
    for arm in ("R", "S"):
        v, df = pool(cells, [i for i in CELLS if i[2] == arm])
        info[arm] = (math.sqrt(v) if df else None, df)
    (r, nr), (s, ns) = info["R"], info["S"]
    ratio = r / s if s and r is not None else None
    return info, ratio, bounds_ci(ratio, nr, ns)


class Square:
    """OLS with a column per wave, slot and arm-by-seed cell.

    For contrast l, solve X.T @ h = l for the minimum norm h. Then h.T @ y
    estimates l.T @ beta, and residual SD times norm(h) gives its SE. Reject
    non-estimable contrasts, including gaps from incomplete block designs.
    """

    def __init__(self, rows, key):
        self.rows = [r for r in rows if r.get(key) is not None]
        self.y = np.asarray([r[key] for r in self.rows], dtype=float)
        self.x = np.zeros((len(self.rows), 12))
        for i, row in enumerate(self.rows):
            self.x[i, (row["wave"] - 1) % 4] = 1
            self.x[i, 4 + row["slot"]] = 1
            self.x[i, self.symbol(row["seed"], row["arm"])] = 1
        self.rank = int(np.linalg.matrix_rank(self.x)) if self.rows else 0
        self.df = len(self.rows) - self.rank
        self.res = self.residual(self.y)
        self.sd = math.sqrt((self.res @ self.res) / self.df) if self.df else None

    @staticmethod
    def symbol(seed, arm):
        return 8 + 2 * (seed - 2) + int(arm != "S")

    def residual(self, y):
        return y - self.x @ np.linalg.lstsq(self.x, y, rcond=None)[0]

    def contrast(self, vector):
        if self.df < 1:
            return None, None, self.df
        h = np.linalg.lstsq(self.x.T, vector, rcond=None)[0]
        if np.linalg.norm(self.x.T @ h - vector) > 1e-10:
            return None, None, self.df
        return float(h @ self.y), self.sd * math.sqrt(h @ h), self.df

    def arms(self, seeds=SEEDS):
        vector = np.zeros(12)
        for seed in seeds:
            vector[self.symbol(seed, "S")] = -1. / len(seeds)
            vector[self.symbol(seed, "R")] = 1. / len(seeds)
        return self.contrast(vector)

    def block(self, col, ref):
        vector = np.zeros(12)
        vector[col], vector[ref] = 1., -1.
        return self.contrast(vector)[0]
