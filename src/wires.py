"""Independent finite audit for the bounded-sum routing labels and job templates.
Build the jobs, test all candidate low-digit fills including repeated tokens,
and check consistency of the intended filling for every truth assignment."""

from itertools import product, combinations_with_replacement
from collections import Counter, defaultdict
from pathlib import Path
from math import prod
import random
import json


def route(p):
    if len(next(iter(p))) == 1:
        return {x: [x, y] for x, y in p.items()}
    K = sorted({x[0] for x in p})
    R = {}
    adj = defaultdict(list)
    for x, y in p.items():
        adj[x[1:]].append((y[1:], x))
    for a in K:
        match = {}

        def aug(u, seen):
            for v, x in adj[u]:
                if v in seen:
                    continue
                seen.add(v)
                if v not in match or aug(match[v][0], seen):
                    match[v] = (u, x)
                    return True
            return False

        for u in adj:
            assert aug(u, set())
        q = {u: v for v, (u, x) in match.items()}
        sub = route(q)
        for v, (u, x) in match.items():
            adj[u].remove((v, x))
            R[x] = [x] + [(a,) + z for z in sub[u]] + [p[x]]
    return R


def test(d, n, tau, pos, cnt):
    b = 3
    while 3 * b**d < n:
        b += 1
    allx = list(product(*([range(b)] * d + [range(3)])))
    p = {x: (allx[tau[i]] if i < n else x) for i, x in enumerate(allx)}
    chain = route(p)
    h = 2 * d + 1
    axes = list(range(d + 1)) + list(reversed(range(d)))
    for j in range(h):
        assert len({v[j] for v in chain.values()}) == len(allx)
        for v in chain.values():
            assert all(z == a or k == axes[j] for k, (z, a) in enumerate(zip(v[j], v[j + 1])))
    types = ["P", "N", "X", "Y", "S", "C", "D"] + list(range(1, h))
    rad = [4] * len(types) + [3 * b] * (d + 1) + [3 * (d + 1) * b * b] + [3 * b] * 2
    L = 100 * prod(rad)
    T = 10 * L
    codes = {}
    signals = {}

    def add(t, i, v, S, j=None):
        tag = [0, 0]
        if j is not None and j < h:
            tag[j % 2] = v[axes[j]]
        dig = [int(t == a) for a in types] + list(v) + [sum(a * a for a in v)] + tag
        c = 0
        for x, r in zip(dig, rad):
            c = c * r + x
        codes[t, i] = L + 10 * c
        signals[t, i] = S

    R = []
    wire = {}
    for i, x in enumerate(allx[:n]):
        for t in "PN":
            add(t, i, x, [0, 1])
        add("X", i, x, [0, 1], 0)
        add("Y", i, x, [0, 1], h)
        add("S", i, x, [0, 2])
        if i % 3 == 0:
            add("C", i, x, [1, 0, 0])
        A = chain[x]
        wire[i] = [("X", i)]
        for j in range(1, h):
            add(j, i, A[j], [0, 1], j)
            wire[i].append((j, i))
        wire[i].append(("Y", tau[i]))
    add("D", 0, (0,) * (d + 1), [1] * (2 * n // 3) + [0] * (4 * n // 3))
    for i in range(n):
        R.extend([([("P", i), ("X", i), ("S", i)], 2), ([("N", i), ("Y", i), ("S", i)], 2)])
        v, w = ("P", "N") if pos[i] else ("N", "P")
        R.extend([([(v, i), ("C", i - i % 3), ("D", 0)], 1), ([(w, i), ("D", 0)], 1)])
        R.extend(([a, b], 1) for a, b in zip(wire[i], wire[i][1:]))
    assert Counter(x for M, t in R for x in M) == Counter(
        {k: len(S) for k, S in signals.items()}
    )
    assert sum(t for M, t in R) == sum(map(sum, signals.values()))
    wanted = {sum(codes[x] for x in M): Counter(M) for M, t in R}
    assert len(wanted) == len(R)
    for arity in (2, 3):
        for tpl in combinations_with_replacement(codes, arity):
            v = sum(codes[x] for x in tpl)
            if v in wanted:
                assert Counter(tpl) == wanted[v]
            cnt["candidate_fills"] += 1
    jobs = [codes[x] + v for x, S in signals.items() for v in S]
    cut = Counter()
    for M, t in R:
        gap = T - sum(codes[x] for x in M) - t
        assert gap > 6 * L
        jobs.append(gap)
        for S in product(*[set(signals[x]) for x in M]):
            # Work backwards from T. Include all possible internal times.
            u = T
            for x, s in zip(M[::-1], S[::-1]):
                u -= codes[x] + s
                cut[u] += 1
                assert u > 0
            assert u - gap == t - sum(S)
    assert sum(jobs) == T * len(R)
    for v in product([0, 1], repeat=n):
        U = []
        truth = [int(x == y) for x, y in zip(v, pos)]
        for i in range(n):
            x = v[i]
            a = truth[i]
            l = i - i % 3
            w = next((j for j in range(l, l + 3) if truth[j]), l)
            c = int(i == w)
            U.extend(
                [
                    [x, x, 2 - 2 * x],
                    [1 - x, 1 - x, 2 * x],
                    [1 - a, c, max(a - c, 0)],
                    [a, 1 - max(a, c)],
                ]
            )
            U.extend([[1 - x, x] for j in range(h - 1)])
            U.append([1 - x, v[tau[i]]])
        used = Counter((k, s) for (M, t), V in zip(R, U) for k, s in zip(M, V))
        assert used == Counter((k, s) for k, S in signals.items() for s in S)
        err = [sum(V) - t for (M, t), V in zip(R, U)]
        bad = sum(not any(truth[l : l + 3]) for l in range(0, n, 3))
        fail = sum(v[i] != v[tau[i]] for i in range(n))
        assert not sum(err) and sum(x * x for x in err) == 2 * bad + fail
        cnt["assignments"] += 1
    cnt["formulas"] += 1
    cnt["templates"] += len(R)


def main(out):
    rng = random.Random(900826)
    cnt = Counter()
    for d in (1, 2, 3):
        for n in (3, 6, 9):
            for k in range(3):
                tau = list(range(n))
                if k:
                    rng.shuffle(tau)
                pos = [rng.randrange(2) for _ in tau]
                test(d, n, tau, pos, cnt)
    print(cnt)
    assert dict(cnt) == json.loads((out / "checks.json").read_text())["wires"]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    main(Path(__file__).resolve().parent.parent / "results")
