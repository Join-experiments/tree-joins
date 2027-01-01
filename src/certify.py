"""Full-support exact minimum certificates. Floating LP proposes prices only.
Every reported lower bound and exact decision has a separate integer check."""

import os

for v in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[v] = "1"
from pathlib import Path
import json
import sys
import math
import time
import warnings
from math import prod
import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import linprog, OptimizeWarning
from itertools import combinations, permutations
from stars import data, pairbound

warnings.filterwarnings("ignore", category=OptimizeWarning)


def seed(H):
    # Generate feasible primal cells by re-sorting partial products in both orders.
    n = sum(k for x, k in H[0])
    p = len(H)
    ar = [np.repeat(np.arange(len(h)), [k for x, k in h]) for h in H]
    vals = [np.array([x for x, k in h], dtype=np.int64) for h in H]
    best = 10**50
    out = None
    cells = []
    for order in permutations(range(p)):
        if order[0] > order[1]:
            continue
        for same in [False, True]:
            V = np.ones(n, dtype=np.int64)
            indices = [None] * p
            for t, j in enumerate(order):
                s = np.argsort(V, kind="stable")
                if not (t == 1 and same):
                    s = s[::-1]
                indices[j] = np.empty(n, dtype=np.int64)
                indices[j][s] = ar[j]
                V *= vals[j][indices[j]]
            value = int(V.sum())
            z = np.ravel_multi_index(tuple(indices), tuple(map(len, H)))
            a, k = np.unique(z, return_counts=True)
            if value < best:
                best = value
                out = (a, k)
            cells.append(a)
    return np.unique(np.concatenate(cells)), best, out


def baselines(H):
    n = sum(k for x, k in H[0])
    m, q, b, _ = data(H, n)
    pair = pairbound(H, m, b)
    extras = [(a[0][0], a[1][0] - a[0][0]) for a in H]
    linear = b + q * min(m // x // y * f * g for (x, f), (y, g) in combinations(extras, 2))
    # Integer Jensen from a lower integer nth-root test, exact ceiling by exponentiation.
    G = prod(x**k for a in H for x, k in a)
    z = sum(k * math.log(x) for a in H for x, k in a)
    t = math.ceil(n * math.exp(z / n))
    rhs = G * pow(n, n)
    while t**n < rhs:
        t += 1
    while (t - 1) ** n >= rhs:
        t -= 1
    return max(pair, linear, t), pair, linear, t, q


def certificate(H, limit):
    dims = tuple(map(len, H))
    p = len(dims)
    offs = np.cumsum((0,) + dims)[:-1]
    nt = sum(dims)
    freq = np.array([x for h in H for x, k in h], dtype="int64")
    margins = np.array([k for h in H for x, k in h], dtype="int64")
    base, pair, linear, gm, q = baselines(H)
    cols, ub, primal = seed(H)
    record = dict(base=base, pair=pair, linear=linear, gm=gm, q=q, greedy=ub)
    assert base <= ub

    def pack(pr):
        a, k = pr
        return [[int(x), int(y)] for x, y in zip(a, k) if y]

    if base == ub:
        return dict(record, lo=base, up=ub, reason="simple", rounds=0, primal=pack(primal))
    if prod(dims) > limit:
        return dict(record, lo=base, up=ub, reason="limit", rounds=0, primal=pack(primal))
    cells = np.arange(prod(dims))
    subs = np.array(np.unravel_index(cells, dims)).T + offs
    cost = np.prod(freq[subs], axis=1)
    assert int(cost.max()) == prod(h[-1][0] for h in H)
    # Column generation. Pricing checks all cells. Select one cheapest
    # reduced cost per frequency and the worst global offenders.
    lo = base
    dual = None
    for iteration in range(1, 41):
        ax = csc_matrix(
            (
                np.ones(len(cols) * p),
                subs[cols].reshape(-1),
                np.arange(0, len(cols) * p + 1, p),
            ),
            shape=(nt, len(cols)),
        )
        R = linprog(
            cost[cols],
            A_eq=ax,
            b_eq=margins,
            bounds=(0, None),
            method="highs-ds",
            options={"threads": 1, "time_limit": 8},
        )
        if not R.success:
            break
        hist = np.rint(R.x).astype(np.int64)
        if np.all(hist >= 0) and np.array_equal(ax @ hist, margins):
            x = int(hist @ cost[cols])
            if x < ub:
                ub = x
                primal = (cols, hist)
        scale = 100000
        while max(abs(R.eqlin.marginals)) * scale > 2**56 or int(cost.max()) * scale > 2**60:
            scale //= 10
        assert scale
        # Round the prices, then optimize each side with integer best responses.
        price = np.rint(R.eqlin.marginals * scale).astype(np.int64)
        viol = cost * scale - price[subs].sum(axis=1)
        delta = viol.copy()
        for j in range(p):
            temp = np.full(nt, np.iinfo(np.int64).max, dtype="int64")
            np.minimum.at(temp, subs[:, j], delta)
            sl = slice(offs[j], offs[j] + dims[j])
            price[sl] += temp[sl]
            delta -= temp[subs[:, j]]
        assert delta.min() >= 0
        lower = -(-sum(int(x) * int(y) for x, y in zip(price, margins)) // scale)
        if lower > lo:
            dual = (scale, price.tolist())
            lo = lower
        assert lo <= ub
        if lo == ub or viol.min() >= -p:
            break
        neg = np.where(viol < 0)[0]
        best = neg[np.argpartition(viol[neg], min(len(neg) - 1, nt * 2))[: nt * 2]]
        add = [best]
        for j in range(p):
            a = subs[neg, j]
            temp = np.full(nt, np.iinfo(np.int64).max, dtype="int64")
            np.minimum.at(temp, a, viol[neg])
            idx = np.flatnonzero(viol[neg] == temp[a])
            add.append(neg[idx[np.unique(a[idx], return_index=True)[1]]])
        new = np.unique(np.concatenate([cols] + add))
        if len(new) == len(cols):
            break
        cols = new
    return dict(
        record, lo=lo, up=ub, reason="prices", rounds=iteration, primal=pack(primal), dual=dual
    )


def key(H):
    return tuple(tuple(tuple(p) for p in h) for h in H)


def run(src, out, limit):
    rows = json.loads((src / "catalogs.json").read_text())
    seen = {}
    start = time.time()
    with (out / "proofs.jsonl").open("w") as f:
        for a in sorted(rows, key=lambda r: r["cells"]):
            H = key(a["H"])
            if H in seen:
                continue
            z = certificate(H, limit)
            seen[H] = z
            f.write(json.dumps(dict(H=H, **z), separators=(",", ":")) + "\n")
            if len(seen) % 25 == 0:
                print(
                    len(seen),
                    a["cells"],
                    round(time.time() - start, 2),
                    sum(x["lo"] > x["base"] for x in seen.values()),
                    flush=True,
                )
                f.flush()
    print(len(seen), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
