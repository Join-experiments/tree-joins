"""Exhaust all catalogs in specified finite boxes. No message passing in the oracle."""

from itertools import permutations, product, combinations_with_replacement
from math import prod
from collections import Counter
from pathlib import Path
import json
import additive
import cube
from excess import graph, floors


def enumerate_maps(ds, rs):
    # Enumerate the incidence maps. Symmetry removes independent permutations
    # of each label set and of rows at each relation. Keep live row IDs.
    seen = set()
    choices = []
    for n, C in rs:
        options = []
        for j, (i, runs) in enumerate(C.items()):
            deg = tuple(x for x, m in runs for _ in range(m))
            A = set()
            for perm in set(permutations(deg)) if i in seen else (deg,):
                seq = tuple(v for v, k in enumerate(perm) for _ in range(k))
                if j:
                    A.update(permutations(seq))
                else:
                    A.add(seq)
            options.append(A)
            seen.add(i)
        choices.append([Counter(zip(*cols)) for cols in product(*options)])
    labels = list(product(*(range(d) for d in ds.values())))
    # Under bag semantics all duplicates on a matching assignment are live.
    options = [
        [
            [(tuple(x[i] for i in C), tab[tuple(x[i] for i in C)]) for x in labels]
            for tab in opts
        ]
        for (_, C), opts in zip(rs, choices)
    ]
    best = {("r", i): n for i, (n, _) in enumerate(rs)} | {("x", i): d for i, d in ds.items()}
    totals = set()
    for a in product(*options):
        rows = [{} for _ in rs]
        keys = [set() for _ in ds]
        v = 0
        for coord, comb in zip(labels, zip(*a)):
            mass = prod(m for _, m in comb)
            if mass:
                v += mass
                for d, (k, c) in zip(rows, comb):
                    d[k] = c
                for s, x in zip(keys, coord):
                    s.add(x)
        totals.add(v)
        for i, r in enumerate(rows):
            best["r", i] = min(best["r", i], sum(r.values()))
        for i, s in enumerate(keys):
            best["x", i] = min(best["x", i], len(s))
    return best, totals, prod(map(len, options))


def boxes():
    # Domains, relation incidence sets and common inclusive row cap.
    for sizes, shape, cap in [
        ((3,), [(0,)] * 3, 4),
        ((2, 2), [(0,), (0, 1), (1,)], 4),
        ((2, 2), [(0,), (0,), (0, 1), (1,)], 3),
        ((2, 2, 2), [(0,), (1,), (2,), (0, 1, 2)], 3),
        ((2, 2, 2), [(0,), (0, 1), (1, 2), (2,)], 3),
        ((2, 3), [(0,), (0, 1), (1,)], 3),
    ]:
        ds = dict(enumerate(sizes))
        runs = {
            (k, n): [
                tuple(sorted(Counter(p).items()))
                for p in combinations_with_replacement(range(n + 1), d)
                if sum(p) == n
            ]
            for k, d in ds.items()
            for n in range(1, cap + 1)
        }
        catalogs = [
            [
                (n, dict(zip(C, A)))
                for n in range(1, cap + 1)
                for A in product(*(runs[k, n] for k in C))
            ]
            for C in shape
        ]
        yield ds, product(*catalogs)


def audit():
    stats = Counter()
    for ds, box in boxes():
        for rs in box:
            best, V, ways = enumerate_maps(ds, rs)
            b = max(best.values())
            assert best == floors(*graph(ds, rs)), (ds, rs, best)
            assert min(V) >= b
            stats.update(catalogs=1, maps=ways, supports=len(best), empty=int(b == 0))
            zero = any(h[0][0] == 0 for n, C in rs for h in C.values())
            stats.update(haszero=int(zero), positive_b_with_zero=int(zero and b > 0))
            for s in [0, 1, 4] if b else [0]:
                target = tuple(sorted(v for v in V if v <= b + s))
                ans = cube.near(ds, rs, s)
                assert ans == (b, target), (ds, rs, b, V, ans)
                stats["support_runs"] += 1
            if b and target and max(target) - min(target) + 1 > len(target):
                stats["gap"] += 1
            if not zero:
                B = sum(n for n, C in rs) - sum(
                    (sum(i in C for n, C in rs) - 1) * d for i, d in ds.items()
                )
                assert b <= B <= min(V)
                for t in [0, 1, 4]:
                    target = tuple(sorted(v for v in V if v <= B + t))
                    for root in best:
                        ans = additive.near(ds, rs, t, root)
                        assert ans == (B, target), (ds, rs, B, V, root, ans)
                        stats["positive_runs"] += 1
        print(stats, flush=True)
    return dict(stats)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    a = audit()
    assert (
        a
        == json.loads(
            (Path(__file__).resolve().parent.parent / "results" / "checks.json").read_text()
        )["audit_small"]
    )
