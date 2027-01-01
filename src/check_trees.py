"""Check both tree algorithms by enumerating the unpruned boundary streams."""

from itertools import permutations, accumulate
from functools import lru_cache
from collections import Counter, defaultdict
import random
import sys
import json
import pathlib
import time

import additive
import cube

base = pathlib.Path(__file__).resolve().parent.parent / "results"


rng = random.Random(20261226)


@lru_cache(maxsize=2000)
def ps(v):
    return tuple(set(permutations(v)))


def solve(n, graph, root, pre=None):
    vals = {(1,) * n[root]}
    for child, ds in graph[root].items():
        if child == pre:
            continue
        childvalues = solve(n, graph, child, root)
        edgevalues = set()
        if child[0] == "x":
            for v in childvalues:
                for w in ps(v):
                    edgevalues.add(tuple(sorted(x for x, d in zip(w, ds) for _ in range(d))))
        else:
            q = list(accumulate([0, *ds]))
            for v in childvalues:
                for w in ps(v):
                    edgevalues.add(tuple(sorted(sum(w[i:j]) for i, j in zip(q, q[1:]))))
        vals = {
            tuple(sorted(x * y for x, y in zip(v, w)))
            for v in vals
            for e in edgevalues
            for w in ps(e)
        }
    return vals


def case(i):
    pos = i % 3 == 1
    graph = defaultdict(dict)
    n = {}
    ds = {}

    def domain():
        v = len(ds)
        ds[v] = n["x", v] = rng.randint(1, 3 + (i % 4 == 0))
        return v

    def add(varlist):
        count = rng.randint(max(ds[v] for v in varlist) if pos else 1, 5 + (i % 7 == 0))
        rv = ("r", len(rs))
        n[rv] = count
        rs.append((count, {}))
        for v in varlist:
            xv = ("x", v)
            allpos = pos or (ds[v] <= count and rng.random() < 0.52)
            a = [int(allpos)] * ds[v]
            for _ in range(count - sum(a)):
                a[rng.randrange(len(a))] += 1
            graph[xv][rv] = graph[rv][xv] = a
            rs[-1][1][v] = tuple(sorted(Counter(a).items()))

    rs = []
    active = [domain()]
    for _ in range(rng.randint(0, 3)):
        pick = rng.choice(active)
        fresh = [domain() for _ in range(rng.choice((1, 1, 2)))]
        add([pick] + fresh)
        active += fresh
    for x in active:
        for _ in range(
            rng.randint(max(0, 2 - len(graph["x", x])), 3 if len(active) == 1 else 2)
        ):
            add([x])
    return n, graph, ds, rs


def main(count):
    metrics = Counter()
    begin = time.time()
    for i in range(count):
        n, G, ds, rs = case(i)
        raw = solve(n, G, ("r", 0))
        vals = {sum(v) for v in raw}
        metrics["catalogs"] += 1
        metrics["total_root_streams"] += len(raw)
        metrics["max_nodes"] = max(metrics["max_nodes"], len(n))
        metrics["attainable_cardinalities"] += len(vals)
        positive = all(0 not in d for a in G.values() for d in a.values())
        metrics["positive"] += positive
        if 0 in vals:
            assert cube.near(ds, rs, 6) == (0, (0,))
            metrics["zero"] += 1
            continue
        metrics["nonempty_with_zero_degrees"] += not positive
        if positive:
            b = max(n.values())
        else:
            b = max(min(sum(x > 0 for x in v) for v in solve(n, G, root)) for root in n)
        for s in [0, 1, 3, 4 + (i % 5)]:
            expect = tuple(sorted(x for x in vals if x <= b + s))
            if expect:
                metrics["cube_nonempty"] += 1
            actual = cube.near(ds, rs, s)
            assert actual == (b, expect), (i, ds, rs, b, expect, actual)
            metrics["cube"] += 1
            if positive:
                B = sum(n[v] for v in n if v[0] == "r") - sum(
                    n[v] * (len(G[v]) - 1) for v in n if v[0] == "x"
                )
                expect = tuple(sorted(x for x in vals if x <= B + s))
                if expect:
                    metrics["additive_nonempty"] += 1
                root = rng.choice(list(n))
                actual = additive.near(ds, rs, s, root)
                assert actual == (B, expect), (i, ds, rs, root, B, expect, actual)
                metrics["additive"] += 1
        if i % 100 == 0:
            print(i, time.time() - begin, dict(metrics), flush=True)
    print(dict(metrics))
    if count == 1800:
        assert dict(metrics) == json.loads((base / "checks.json").read_text())["compare"]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1800)
