"""All attainable counts within t of the additive floor on a positive incidence tree.
Python 3.11+. Like cube.py, accepts sorted runs (degree, multiplicity).
Only the graph reader and traversal are shared with the support-floor code.
An exception is p>0 (exact excess) or -q<0 (hidden excess, price q).
State (exceptions,c) -> maximum marked units. Zero is the unit in excess coordinates.
"""

from collections import Counter
from functools import lru_cache

from excess import graph, order


def without(a, v):
    i = a.index(v)
    return a[:i] + a[i + 1 :]


def save(table, A, c, u):
    if u >= 0:
        table[A, c] = max(u, table.get((A, c), -1))


def admissible(A, c, t):
    return c + sum(x * x for x in A if x > 0) <= t and sum(x * (x - 1) for x in A if x < 0) <= c


def report(x, t):
    # Disjoint outputs: forgotten, explicit, or hidden with known cost.
    assert x > 0
    yield (), 0
    if x * x <= t:
        yield (x,), 0
    for q in range(1, min(x - 1, t // x) + 1):
        yield (-q,), q * x


def combine(x, y, t):
    if x > y:
        x, y = y, x
    if y < 0:
        return
    if x < 0:
        q, r = divmod(-x - y, 1 + y)
        if q >= 0 and r == 0:
            yield ((-q,) if q else ()), q * y
    else:
        for E, k in report(x + y + x * y, t):
            yield E, k + x * y


@lru_cache(maxsize=4096)
def pairs(A, B, t):
    work = {(A, B, (), 0, 0)}
    done = set()
    while work:
        nxt = set()
        for a, b, E, delta, j in work:
            if not a and not b:
                done.add((E, delta, j))
                continue
            if not a:
                a, b = b, a
            x = a[0]
            for y in (0, *set(b)):
                rem = without(b, y) if y else b
                for m, h in combine(x, y, t):
                    new = tuple(sorted(E + m))
                    # Child costs are added by multiply. Only monotone lower
                    # bounds on the final charge are available at this point.
                    if (
                        sum(x * x for x in new if x > 0) + delta + h <= t
                        and sum(x * (x - 1) for x in new if x < 0) <= t
                    ):
                        nxt.add((a[1:], rem, new, delta + h, j + bool(y)))
        work = nxt
    return done


def multiply(L, R, n, t):
    out = {}
    for (a, c), u in L.items():
        for (b, d), v in R.items():
            if c + d > t:
                continue
            for E, h, j in pairs(a, b, t):
                k = c + d + h
                if admissible(E, k, t):
                    save(out, E, k, u + v + j - n)
    return out


@lru_cache(maxsize=4096)
def subbags(A):
    pairs = [((), ())]
    for x, m in Counter(A).items():
        pairs = [
            (take + (x,) * i, rest + (x,) * (m - i))
            for take, rest in pairs
            for i in range(m + 1)
        ]
    return pairs


@lru_cache(maxsize=8192)
def bins(A, d, t):
    ans = []
    for part, rest in subbags(A):
        units = d - len(part)
        if units < 0:
            continue
        v = d - 1 + sum(x for x in part if x > 0)
        neg = {x for x in part if x < 0}
        if len(neg) == 1:
            x = next(iter(neg))
            ans.append((rest, units, x, -x * v))
        elif not neg and v:
            for E, h in report(v, t):
                if E:
                    ans.append((rest, units, E[0], h))
    return ans


def group(L, H, t):
    out = {}
    ones = sum(m for d, m in H if d == 1)
    # Number of used ordinary rows and number of consumed singleton bins.
    work = {(A, (), c, 0, 0, u) for (A, c), u in L.items()}
    for d, m in H:
        if d > t + 1:
            break
        all_states = set(work)
        for _ in range(min(m, t)):
            nxt = set()
            for a, E, c, i, j, u in work:
                if len(E) >= t:
                    continue
                for rest, units, x, h in bins(a, d, t):
                    if i + units > u:
                        continue
                    new = tuple(sorted(E + (x,)))
                    if admissible(new, c + h, t):
                        nxt.add((rest, new, c + h, i + units, j + (d == 1), u))
            if not nxt:
                break
            all_states.update(nxt)
            work = nxt
        work = all_states
    for a, E, c, i, j, u in work:
        if not a:
            save(out, E, c, min(ones - j, u - i))
    return out


@lru_cache(maxsize=4096)
def batches(x, d, t):
    # For a hidden key the emitted prices sum to -x-(d-1).
    if x < 0:
        target = -x - d + 1
        if target < 0:
            return set()
        stack = [((), target, 1)]
        out = set()
        while stack:
            E, r, lo = stack.pop()
            if r == 0:
                out.add((tuple(reversed(E)), 0))
            elif len(E) < d:
                for q in range(lo, r + 1):
                    stack.append((E + (-q,), r - q, q))
        return out
    work = {((), (d - 1) * x)}
    for _ in range(d):
        nxt = set()
        for E, c in work:
            for m, h in report(x, t):
                new = tuple(sorted(E + m))
                if admissible(new, c + h, t):
                    nxt.add((new, c + h))
        work = nxt
        if not work:
            break
    return work


def copy(L, H, t):
    n = sum(k for d, k in H)
    rows = sum(d * k for d, k in H)
    ones = sum(k for d, k in H if d == 1)
    out = {}
    for (A, c), u in L.items():
        free = n - u - len(A)
        if free > ones:
            continue
        work = {(A, (), c, 0)}
        for d, m in H:
            if d > t + 1:
                break
            if d == 1:
                m -= free
            all_states = set(work)
            for _ in range(min(m, len(A))):
                nxt = set()
                for rem, E, k, z in work:
                    for x in set(rem):
                        for batch, h in batches(x, d, t):
                            new = tuple(sorted(E + batch))
                            if admissible(new, k + h, t):
                                nxt.add((without(rem, x), new, k + h, z + d))
                if not nxt:
                    break
                all_states.update(nxt)
                work = nxt
            work = all_states
        for rem, E, k, z in work:
            if not rem:
                save(out, E, k, rows - z - free)
    return out


def near(ds, rs, t, root=("r", 0)):
    if type(t) != int or t < 0:
        raise ValueError("nonnegative integer budget required")
    adj, size = graph(ds, rs)
    nodes, par = order(adj, root)
    if any(d <= 0 for n, C in rs for h in C.values() for d, m in h):
        raise ValueError("degrees must be positive")
    B = sum(n for n, C in rs) - sum((len(adj["x", x]) - 1) * n for x, n in ds.items())
    tables = {}
    for v in reversed(nodes):
        T = None
        for u, h in adj[v]:
            if u == par[v]:
                continue
            L = (copy if v[0] == "r" else group)(tables.pop(u), h, t)
            T = L if T is None else multiply(T, L, size[v], t)
        tables[v] = T if T is not None else {((), 0): size[v]}
    return B, tuple(sorted(B + c for E, c in tables[root] if not E))


def clear():
    for f in pairs, subbags, bins, batches:
        f.cache_clear()
