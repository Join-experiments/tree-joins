"""Recompute the effect of retaining key identities on the 255 eligible subplans."""

from pathlib import Path
import csv
import sys
import json
import hashlib
from decimal import Decimal
from collections import Counter
from math import prod, ceil

from stats import loader, queries, reduce_join, signature
from stars import data, pairbound


base = Path(__file__).resolve().parent.parent / "results"
inputs = base.parent / "data"


def key(H):
    return tuple(tuple(map(tuple, h)) for h in H)


def main(src):
    for r in csv.DictReader((inputs / "inputs.csv").open()):
        assert hashlib.sha256((src / r["name"]).read_bytes()).hexdigest() == r["sha256"]
    rows = {
        int(r["idx"]): r
        for r in csv.DictReader((base / "stats/verified.csv").open())
        if r["typ"] == "sub" and r["kind"] == "star"
    }
    cert = [
        json.loads(l)
        for f in sorted((base / "stats").glob("price_*.jsonl"))
        for l in f.read_text().splitlines()
    ]
    cert = {key(r["H"]): r for r in cert}
    models = {
        m: list(map(Decimal, (inputs / (m + ".txt")).read_text().splitlines()))
        for m in ["bayescard", "deepdb", "flat", "neurocard"]
    }
    load = loader(src)
    parents = {}
    out = []
    for typ, i, parent, y, atoms in queries(src):
        if typ == "full":
            parents[i] = atoms
            continue
        if i not in rows:
            continue
        keep = frozenset(t for t, f, c in atoms)
        if signature(parents[parent], keep) != signature(atoms, keep):
            continue
        r = rows[i]
        b, l, u, a, s = map(int, (r["baseline"], r["lb"], r["ub"], r["actual"], r["scale"]))
        bridge, g = load(atoms)
        assert bridge is None
        keys = reduce_join(bridge, g)[1][0]
        fs = g[0]
        hot = sorted(keys, key=lambda x: (-max(d[x] for d in fs), x))
        H = [tuple(sorted(Counter(d[x] for x in keys).items())) for d in fs]
        minimum = prod(h[0][0] for h in H)
        xb = max(sum(v * m for v, m in h) * minimum // h[0][0] for h in H)
        assert xb <= b
        assert s == prod(h[0][0] for h in H if len(h) == 1)
        idx = sorted((j for j, h in enumerate(H) if len(h) > 1), key=H.__getitem__)
        hs = tuple(H[j] for j in idx)
        proof = cert[hs]
        D, P = proof.get("dual") or (1, [0] * sum(map(len, hs)))
        weight = sum(p * m for p, m in zip(P, [m for h in hs for v, m in h]))
        it = iter(P)
        prices = [{v: next(it) for v, n in h} for h in hs]
        assert l >= s * (-(-weight // D))
        fsum = 0
        penalty = 0
        extras = {}
        left = [Counter(dict(h)) for h in H]
        for j, x in enumerate(hot[:16], start=1):
            for counts, d in zip(left, fs):
                counts[d[x]] -= 1
                if counts[d[x]] == 0:
                    del counts[d[x]]
            z = prod(d[x] for d in fs)
            fsum += z
            val = D * (z // s) - sum(p[fs[k][x]] for k, p in zip(idx, prices))
            assert val >= 0
            penalty += val
            if j in (1, 4, 16) or j == len(hot):
                for k in (1, 4, 16):
                    if k == j or j == len(hot) and k >= j:
                        extras["mass" + str(k)] = max(l, fsum)
                        rem = 0
                        if j < len(hot):
                            unit = prod(min(c) for c in left)
                            rem = max(
                                sum(v * m for v, m in c.items()) * unit // min(c) for c in left
                            )
                        extras["residual" + str(k)] = max(l, fsum + rem)
                        extras["priced" + str(k)] = max(
                            l, fsum, s * (-(-(weight + penalty) // D))
                        )
                        pair = 0
                        if j < len(hot):
                            sub = [sorted(h.items()) for h in left]
                            m, _, linear, _ = data(sub, len(hot) - j)
                            pair = pairbound(sub, m, linear)
                        extras["pair" + str(k)] = max(l, fsum + pair)
                        extras["used" + str(k)] = max(
                            extras["priced" + str(k)], extras["pair" + str(k)]
                        )
        assert max(extras.values()) <= a
        for model, est in models.items():
            K = 1 << max(0, (ceil(est[i]) - 1).bit_length())
            assert K < l or u <= K
            out.append(
                dict(
                    i=i,
                    parent=parent,
                    model=model,
                    K=K,
                    A=a,
                    mindeg=xb,
                    comparison=b,
                    anon=l,
                    upper=u,
                    **extras,
                )
            )
    assert len(out) == 1020
    with Path("identity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for name in list(models) + ["all"]:
        sample = [r for r in out if name == "all" or r["model"] == name]
        keys = ["A", "mindeg", "comparison", "anon"] + [
            label + str(k)
            for k in (1, 4, 16)
            for label in ("mass", "residual", "pair", "priced", "used")
        ]
        print(name, [(k, sum(r[k] > r["K"] for r in sample)) for k in keys])
    for h in [1, 4, 16]:
        S = [r for r in out if r["anon"] <= r["K"] < r["priced" + str(h)]]
        print(h, len(S), len(set(r["i"] for r in S)), len(set(r["parent"] for r in S)))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    main(Path(sys.argv[1]))
