"""Independent integer checks of all JOB-light bounds. Standard library only."""

from pathlib import Path
from math import prod
from itertools import product
from collections import Counter
from statistics import median
import json
import csv
import sys
import additive
from stars import data, pairbound

ROOT = Path(__file__).resolve().parent.parent / "results"


def dual_ok(H, D, P):
    # Explicit cross product within each half. Check all cross-half inequalities
    # by searching the monotone minimum of D*x*y - price(y) for each x.
    assert (
        type(D) == int
        and D > 0
        and len(P) == sum(map(len, H))
        and all(type(a) == int for a in P)
    )
    it = iter(P)
    prices = [{v: next(it) for v, _ in h} for h in H]

    def pairs(indices):
        return sorted(
            (prod(x), sum(prices[i][v] for i, v in zip(indices, x)))
            for x in product(*(prices[i] for i in indices))
        )

    ids = sorted(range(len(H)), key=lambda i: len(H[i]))
    X = pairs(ids[::2])
    Y = pairs(ids[1::2])[::-1]

    def check(lo, hi, a, b):
        if lo >= hi:
            return
        m = (lo + hi) // 2
        x, p = X[m]
        val, j = min((D * x * Y[k][0] - Y[k][1], k) for k in range(a, b + 1))
        assert val >= p
        check(lo, m, a, j)
        check(m + 1, hi, j, b)

    check(0, len(X), 0, len(Y) - 1)
    return prices


def verify(H, r):
    p = len(H)
    profiles = [Counter() for h in H]
    val = 0
    for flat, count in r["primal"]:
        assert type(flat) == type(count) == int and count > 0 and 0 <= flat < prod(map(len, H))
        cost = count
        for i in reversed(range(p)):
            flat, j = divmod(flat, len(H[i]))
            profiles[i][H[i][j][0]] += count
            cost *= H[i][j][0]
        val += cost
    assert val == r["up"] and all(c == Counter(dict(h)) for c, h in zip(profiles, H))
    D, P = r.get("dual") or (1, [0] * sum(map(len, H)))
    prices = dual_ok(H, D, P)
    W = sum(row[v] * n for row, h in zip(prices, H) for v, n in h)
    assert -(-W // D) == r["lo"]
    return val, D, prices, W


def elementary(H, n):
    if not n:
        return 0, 0
    m, q, b, x = data(H, n)
    return pairbound(H, m, b), x


def apply(z, proof):
    H = z["H"]
    a = z["A"]
    n = z["n"]
    for h in H:
        assert sum(m for x, m in h) == n and sorted(set(v for v, k in h)) == [v for v, k in h]
        assert all(type(x) == type(m) == int and min(x, m) > 0 for x, m in h)
    assert len(z["cells"]) == min(n, 16)
    idx = [i for i, h in enumerate(H) if len(h) > 1]
    scale = prod(h[0][0] for h in H if len(h) == 1)
    pair, mindeg = elementary(H, n)
    if len(idx) >= 3:
        up, D, P, W = verify([H[i] for i in idx], proof)
        upper = up * scale
        lo = max(pair, scale * (-(-W // D)))
    else:
        assert proof is None
        upper = lo = pair
        D, P, W = 1, [{} for i in idx], 0
    assert lo <= min(upper, a)
    rs = [(sum(x * k for x, k in h), {0: tuple(map(tuple, h))}) for h in H]
    B, V = additive.near({0: n}, rs, 6)
    assert B == sum(s for s, c in rs) - (len(H) - 1) * n
    assert B <= pair <= lo
    assert min(V, default=B + 7) >= min(lo, B + 7)
    if upper <= B + 6:
        assert upper in V
    r = dict(
        query=z["query"],
        n=n,
        tables=len(H),
        vary=len(idx),
        A=a,
        B=B,
        near=" ".join(map(str, V)),
        mindeg=mindeg,
        pair=pair,
        anon=lo,
        up=upper,
    )
    left = [Counter(dict(h)) for h in H]
    mass = extra = 0
    for j, cell in enumerate(z["cells"], 1):
        assert len(cell) == len(H)
        for C, v in zip(left, cell):
            assert C[v] >= 1
            C[v] -= 1
            if not C[v]:
                del C[v]
        z0 = prod(cell)
        mass += z0
        if len(idx) >= 3:
            delta = D * (z0 // scale) - sum(p[cell[k]] for k, p in zip(idx, P))
            assert delta >= 0
            extra += delta
        if j in (1, 4, 16) or j == n:
            residual, x = elementary([tuple(sorted(c.items())) for c in left], n - j)
            for budget in (1, 4, 16):
                if min(budget, n) != j:
                    continue
                r["mass" + str(budget)] = max(lo, mass)
                r["min" + str(budget)] = max(lo, mass + x)
                r["pair" + str(budget)] = max(lo, mass + residual)
                r["price" + str(budget)] = max(lo, mass, scale * (-(-(W + extra) // D)))
                r["used" + str(budget)] = max(r["pair" + str(budget)], r["price" + str(budget)])
                assert r["used" + str(budget)] <= a
    return r


def digest(rows):
    assert rows
    # For a positive count r, (r-1).bit_length() counts powers of two < r.
    p = lambda v: (v - 1).bit_length()
    names = ["A", "B", "mindeg", "pair", "anon"] + [
        k + str(j) for j in (1, 4, 16) for k in ("mass", "min", "pair", "price", "used")
    ]
    counts = {k: sum(p(r[k]) for r in rows) for k in names}
    return dict(
        N=len(rows),
        vary=dict(Counter(r["vary"] for r in rows)),
        exact=sum(r["anon"] == r["up"] for r in rows),
        equal_actual=sum(r["anon"] == r["A"] for r in rows),
        near=sum(bool(r["near"]) for r in rows),
        settled_by_pair=sum(r["pair"] == r["up"] or r["pair"] > r["B"] + 6 for r in rows),
        lower_improved=sum(r["anon"] > r["pair"] for r in rows),
        named_improved=[sum(r["used" + str(j)] > r["anon"] for r in rows) for j in (1, 4, 16)],
        named_new_queries=[
            sum(p(r["used" + str(j)]) > p(r["anon"]) for r in rows) for j in (1, 4, 16)
        ],
        witness=sum(max(0, p(r["A"]) - p(r["up"])) for r in rows),
        open_count=sum(max(0, min(p(r["A"]), p(r["up"])) - p(r["anon"])) for r in rows),
        powers=counts,
        median_ratio={k: median(r[k] / r["A"] for r in rows) for k in names},
    )


def main(out):
    Z = list(map(json.loads, (out / "catalogs.jsonl").read_text().splitlines()))
    assert [z["query"] for z in Z] == list(range(1, 71))
    proofs = {
        r["query"]: r for r in map(json.loads, (out / "proofs.jsonl").read_text().splitlines())
    }
    R = [apply(z, proofs.pop(z["query"], None)) for z in Z]
    assert not proofs
    res = {"all": digest(R), "at_least_three": digest([r for r in R if r["vary"] >= 3])}
    print(json.dumps(res, indent=1))
    if (out / "results.csv").exists():
        with (out / "results.csv").open() as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in R]
        assert json.loads((out / "summary.json").read_text()) == json.loads(json.dumps(res))
    else:
        with (out / "results.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=R[0])
            w.writeheader()
            w.writerows(R)
        (out / "summary.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "job")
