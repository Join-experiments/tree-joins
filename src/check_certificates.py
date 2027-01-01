"""Independent exact hull and mixed-radix replay of archived certificates."""

from pathlib import Path
from itertools import product, combinations
from collections import Counter
from math import prod
import csv
import json

base = Path(__file__).resolve().parent.parent / "results"
metrics = Counter()


def audit(h, r):
    dims = [len(v) for v in h]
    size = prod(dims)
    n = sum(x for _, x in h[0])
    assert all(sum(x for _, x in v) == n for v in h)
    assert all(len(dict(v)) == len(v) for v in h)
    assert all(type(x) == type(y) == int and min(x, y) > 0 for v in h for x, y in v)
    step = [prod(dims[i + 1 :]) for i in range(len(dims))]
    margins = [Counter() for v in h]
    cost = 0
    for cell, mul in r["primal"]:
        assert type(cell) == type(mul) == int and 0 <= cell < size and mul > 0
        p = mul
        for j, s in enumerate(step):
            z = h[j][cell // s % dims[j]][0]
            p *= z
            margins[j][z] += mul
        cost += p
    assert all(dict(u) == dict(v) for u, v in zip(margins, h))
    assert cost == r["up"]
    metrics["primal"] += 1
    if r.get("dual"):
        d, prices = r["dual"]
        assert d > 0 and len(prices) == sum(dims) and all(type(x) == int for x in [d, *prices])
        q = iter(prices)
        col = [[(x, next(q)) for x, k in v] for v in h]
        value = sum(k * p for p, k in zip(prices, [k for v in h for x, k in v]))
        ids = range(len(h))
        best = min(
            (max(prod(dims[i] for i in key), prod(dims[i] for i in ids if i not in key)), key)
            for count in range(1, len(h))
            for key in combinations(ids, count)
        )[1]

        def partial(key):
            out = {}
            for partial in product(*(col[i] for i in key)):
                x = prod(v for v, p in partial)
                p = sum(z for _, z in partial)
                if x not in out or p > out[x]:
                    out[x] = p
            return sorted(out.items())

        # For decreasing slope lines x -> a*x - b find the lower envelope.
        # Remove a middle line if its left crossover is no earlier than its right.
        hull = []
        for g, j in reversed(partial(best)):
            while len(hull) >= 2:
                (a, b), (e, f) = hull[-2:]
                if (b - f) * (e - g) < (f - j) * (a - e):
                    break
                hull.pop()
            hull.append((g, j))
        ptr = 0
        for x, y in partial(i for i in ids if i not in best):

            def calc(t):
                return d * x * hull[t][0] - hull[t][1]

            while ptr + 1 < len(hull) and calc(ptr + 1) <= calc(ptr):
                ptr += 1
            assert calc(ptr) >= y
        lower = -(-value // d)
        assert max(lower, r.get("base", 0)) == r["lo"] <= r["up"]
        metrics["tight_duals"] += int(lower == r["up"])
        metrics["dual"] += 1
        metrics["implicit_cells"] += size
    else:
        # Check the elementary lower bound on the seven dual-free records.
        m = prod(u[0][0] for u in h)
        lin = n * m + sum((x - u[0][0]) * k * (m // u[0][0]) for u in h for x, k in u)
        inc = [[x - u[0][0] for x, k in u for _ in range(k)] for u in h]
        pair = lin + sum(
            sum(x * y for x, y in zip(inc[i], inc[j][::-1])) * (m // h[i][0][0] // h[j][0][0])
            for i, j in combinations(range(len(h)), 2)
        )
        geom = n**n * prod(x**k for v in h for x, k in v)
        q = max(0, sum(x > 0 for a in inc for x in a) - n)
        f = lin + q * min(
            (a[1][0] - a[0][0]) * (b[1][0] - b[0][0]) * (m // a[0][0] // b[0][0])
            for a, b in combinations(h, 2)
        )
        assert (
            pair == r["lo"] or f == r["lo"] or (r["lo"] - 1) ** n < geom <= r["lo"] ** n
        ) and r["lo"] <= cost
        metrics["elementary"] += 1
    metrics["equal"] += int(r["lo"] == r["up"])


def run():
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    raw = [
        json.loads(l)
        for file in sorted((base / "stats").glob("price_*.jsonl"))
        for l in file.read_text().splitlines()
    ]
    by_h = {str(r["H"]): r for r in raw}
    assert len(by_h) == len(raw) == 525
    for r in raw:
        audit(r["H"], r)
    q = json.loads((base / "stats/catalogs.json").read_text())
    rows = list(csv.DictReader((base / "stats/verified.csv").open()))
    assert len(q) == len(rows) == 690
    for c, r in zip(q, rows):
        u = by_h[str(c["H"])]
        assert (int(r["lb"]), int(r["ub"])) == (c["scale"] * u["lo"], c["scale"] * u["up"])
        assert (r["typ"], int(r["idx"])) == (c["typ"], c["idx"])
    sub = {r["idx"]: r for r in rows if r["typ"] == "sub" and r["kind"] == "star"}
    assert len(sub) == 446
    for r in csv.DictReader((base / "identity.csv").open()):
        c = sub[r["i"]]
        assert (r["anon"], r["upper"], r["A"]) == (c["lb"], c["ub"], c["actual"])
        if int(r["A"]) > int(r["K"]):
            assert int(r["K"]) < int(c["lb"]) or int(c["ub"]) <= int(r["K"])
            metrics[
                "overflow_certificate" if int(r["K"]) < int(c["lb"]) else "fit_witness"
            ] += 1
    results = {"STATS-CEB": dict(metrics)}
    metrics.clear()
    q = list(map(json.loads, (base / "job/catalogs.jsonl").read_text().splitlines()))
    rows = list(csv.DictReader((base / "job/results.csv").open()))
    for r in map(json.loads, (base / "job/proofs.jsonl").read_text().splitlines()):
        i = r["query"] - 1
        v = q[i]
        assert i + 1 == v["query"] == int(rows[i]["query"])
        s = prod(h[0][0] for h in v["H"] if len(h) == 1)
        audit([h for h in v["H"] if len(h) > 1], r)
        assert r["up"] * s == r["lo"] * s == int(rows[i]["anon"])
    results["JOB-light"] = dict(metrics)
    print(results)
    assert results == json.loads((base / "checks.json").read_text())["certificates"]


if __name__ == "__main__":
    run()
