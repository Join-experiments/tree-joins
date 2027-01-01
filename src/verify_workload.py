"""Check stored certificates with Python integers and a separate Monge recursion.
Run on a separate directory to regenerate the STATS-CEB tables."""

import json
import csv
import sys
import hashlib
from collections import Counter
from decimal import Decimal
from itertools import product, combinations
from math import prod
from pathlib import Path
from statistics import median
from stars import solve_star


def key(h):
    return tuple(tuple(map(tuple, x)) for x in h)


def arrays(H):
    return [[x for x, k in h for i in range(k)] for h in H]


def check(r):
    H = key(r["H"])
    p = len(H)
    D = list(map(len, H))
    n = sum(k for x, k in H[0])
    for h in H:
        assert all(type(v) == type(k) == int and min(v, k) > 0 for v, k in h)
        assert sorted(set(v for v, k in h)) == [v for v, k in h] and sum(k for v, k in h) == n
    V = arrays(H)
    m = prod(v[0] for v in V)
    linear = m * n + sum((sum(v) - n * v[0]) * (m // v[0]) for v in V)
    pair = linear + sum(
        sum((a - u[0]) * (b - v[0]) for a, b in zip(u, v[::-1])) * (m // u[0] // v[0])
        for u, v in combinations(V, 2)
    )
    q = max(0, sum(n - h[0][1] for h in H) - n)
    forced = linear + q * min(
        (a[1][0] - a[0][0]) * (b[1][0] - b[0][0]) * (m // a[0][0] // b[0][0])
        for a, b in combinations(H, 2)
    )
    gm = r["gm"]
    assert (gm - 1) ** n < n**n * prod(v**k for h in H for v, k in h) <= gm**n
    assert (pair, q, forced, max(pair, forced, gm)) == (
        r["pair"],
        r["q"],
        r["linear"],
        r["base"],
    )
    C = [Counter() for _ in H]
    total = 0
    for z, k in r["primal"]:
        assert type(z) == type(k) == int and k > 0 and 0 <= z < prod(D)
        cost = k
        for j in reversed(range(p)):
            z, a = divmod(z, D[j])
            C[j][a] += k
            cost *= H[j][a][0]
        total += cost
    assert all([c[i] for i in range(len(h))] == [k for _, k in h] for c, h in zip(C, H))
    assert total == r["up"] and r["lo"] <= total <= r["greedy"]
    lower = r["base"]
    if r.get("dual"):
        den, P = r["dual"]
        assert den > 0 and all(type(v) == int for v in [den] + P) and len(P) == sum(D)
        col = [[(v, P[sum(D[:i]) + j]) for j, (v, k) in enumerate(h)] for i, h in enumerate(H)]

        def make(indices):
            return sorted(
                (prod(v for v, t in a), sum(t for v, t in a))
                for a in product(*(col[i] for i in indices))
            )

        axes = sorted(range(p), key=D.__getitem__)
        I = [axes[-1]] if p == 3 else [axes[-1], axes[0]]
        A = make(I)
        B = make(set(axes) - set(I))[::-1]

        # As a increases, the first minimizing column cannot move left
        # because columns are sorted by decreasing slope.
        def test(i, j, l, r):
            if i >= j:
                return
            mid = (i + j) // 2
            x, v = A[mid]
            x *= den
            y, a = min((x * B[t][0] - B[t][1], t) for t in range(l, r + 1))
            assert y >= v
            test(i, mid, l, a)
            test(mid + 1, j, a, r)

        test(0, len(A), 0, len(B) - 1)
        mass = sum(t * k for t, k in zip(P, (k for h in H for v, k in h)))
        lower = max(lower, -((-mass) // den))
    assert lower == r["lo"]
    if q <= 3:
        opt = solve_star(H, n)["minimum"]
        assert lower <= opt <= total
    else:
        opt = None
    return opt


def write(root, name, L):
    with (root / name).open("w", newline="") as f:
        if L:
            w = csv.DictWriter(f, fieldnames=list(L[0]))
            w.writeheader()
            w.writerows(L)


def run(root, src):
    Q = json.loads((root / "catalogs.json").read_text())
    actual = {
        (a["typ"], int(a["idx"])): int(a["actual"])
        for a in csv.DictReader((root / "actual.csv").open())
    }
    E = {}
    blobs = {x["name"]: x["sha"] for x in json.loads((src / "estimates.json").read_text())}
    for name in ["bayescard", "flat", "deepdb", "neurocard"]:
        f = src / (name + ".txt")
        b = f.read_bytes()
        sha = hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
        assert sha == blobs["stats_CEB_sub_queries_" + name + ".txt"]
        E[name] = list(map(Decimal, f.read_text().splitlines()))
        assert len(E[name]) == 2603
    R = {}
    O = {}
    for path in sorted(root.glob("price_*.jsonl")):
        for line in path.open():
            r = json.loads(line)
            h = key(r["H"])
            assert h not in R
            O[h] = check(r)
            R[h] = r
    assert set(R) == {key(z["H"]) for z in Q} and len(actual) == len(Q)
    from stronger import water

    W = {h: water(h) for h in R}
    L = []
    hits = []
    tallies = Counter()
    for z in Q:
        h = key(z["H"])
        r = R[h]
        s = z["scale"]
        t = z["typ"]
        i = z["idx"]
        baseline = max(r["base"], O[h] or 0, W[h]) * s
        assert W[h] >= r["gm"] and W[h] <= r["up"]
        lb = max(r["lo"] * s, baseline)
        ub = min(r["up"], O[h] or r["up"]) * s
        a = actual[t, i]
        assert lb <= ub and lb <= a and (t == "sub" or a == z["target"])
        row = dict(
            typ=t,
            idx=i,
            parent=z["parent"],
            kind=z["kind"],
            vary=len(h),
            slots=z["n"],
            cells=z["cells"],
            scale=s,
            q=r["q"],
            pair=s * r["pair"],
            forced=s * r["linear"],
            gm=s * r["gm"],
            simple=r["base"] * s,
            baseline=baseline,
            greedy=r["greedy"] * s,
            lb=lb,
            ub=ub,
            actual=a,
        )
        row["water"] = s * W[h]
        L.append(row)
        if t == "sub":
            for name, arr in E.items():
                x = arr[i]
                assert x > 0
                tallies[name, "before"] += int(x < baseline)
                tallies[name, "after"] += int(x < lb)
                if baseline <= x < lb:
                    hits.append(
                        dict(
                            model=name,
                            idx=i,
                            parent=z["parent"],
                            estimate=str(x),
                            baseline=baseline,
                            lower=lb,
                            upper=ub,
                            actual=a,
                            factor=float(lb / x),
                        )
                    )
    write(root, "verified.csv", L)
    write(root, "conflicts.csv", hits)
    report = {}
    for t in ["full", "sub", "distinct"]:
        G = (
            [z for z in L if z["typ"] == t]
            if t != "distinct"
            else list({key(z["H"]): r for z, r in zip(Q, L)}.values())
        )
        I = [z for z in G if z["lb"] > z["baseline"]]

        def dy(z):
            return z["lb"] >= (1 << z["baseline"].bit_length()) + 1 or (
                z["baseline"] & (z["baseline"] - 1) == 0 and z["lb"] > z["baseline"]
            )

        report[t] = dict(
            count=len(G),
            exact=sum(z["lb"] == z["ub"] for z in G),
            strict=len(I),
            strict_exact=sum(z["lb"] == z["ub"] for z in I),
            strict10=sum(10 * z["lb"] >= 11 * z["baseline"] for z in I),
            median_factor=median(z["lb"] / z["baseline"] for z in I),
            max_factor=max(z["lb"] / z["baseline"] for z in I),
            dyadic=sum(map(dy, I)),
            pair_improved=sum(z["lb"] > z["pair"] for z in G),
            greedy_beaten=sum(z["ub"] < z["greedy"] for z in G),
            small_q=sum(z["q"] <= 3 for z in G),
            worst_remaining=max(z["ub"] / z["lb"] for z in G),
        )
    report["models"] = {name: [tallies[name, "before"], tallies[name, "after"]] for name in E}
    report["new_conflicts"] = [
        len(hits),
        len({z["idx"] for z in hits}),
        len({z["parent"] for z in hits}),
        sum(z["factor"] > 1.01 for z in hits),
    ]
    print(json.dumps(report, indent=2))
    (root / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    run(*map(Path, sys.argv[1:]))
