"""Exact join thresholds above the support floor on binary run-length inputs.
Python 3.10+. Standard library, no external code. No loop over a population.

ds: {key: population}; rs: [(row_count, {key: ((degree, multiplicity),...)})].
Runs must be sorted. Keys are hashable, query is a nonempty incidence tree.
near(ds,rs,s) returns (b, sorted attainable counts through b+s) for b>0.
For b=0 it returns (0,(0,)) immediately, deciding the minimum only.
"""

from collections import Counter
from functools import lru_cache


def hist(a):
    return tuple(sorted(Counter(a).items()))


def graph(ds, rs):
    if not rs:
        raise ValueError("empty query")
    adj = {("x", x): [] for x in ds}
    size = {("x", x): n for x, n in ds.items()}
    for i, (m, cols) in enumerate(rs):
        r = ("r", i)
        size[r] = m
        adj[r] = []
        for x, H in cols.items():
            k = ("x", x)
            h = tuple(tuple(t) for t in H)
            if (
                any(d < 0 or n <= 0 for d, n in h)
                or h != tuple(sorted(h, key=lambda v: v[0]))
                or sum(n for d, n in h) != size[k]
                or sum(d * n for d, n in h) != m
            ):
                raise ValueError("inconsistent edge histogram")
            adj[k].append((r, h))
            adj[r].append((k, h))
    if any(n < 0 for n in size.values()) or sum(map(len, adj.values())) != 2 * (len(adj) - 1):
        raise ValueError("negative size or wrong edge count")
    return adj, size


def order(adj, root):
    todo = [root]
    par = {root: None}
    for v in todo:
        for u, h in adj[v]:
            if u == par[v]:
                continue
            if u in par:
                raise ValueError("cycle")
            par[u] = v
            todo.append(u)
    if len(par) != len(adj):
        raise ValueError("disconnected")
    return todo, par


def mass(H, k):
    cost = 0
    for d, n in H:
        if not k:
            break
        x = min(k, n)
        cost += x * d
        k -= x
    if k:
        raise ValueError("rank too large")
    return cost


def zero_edge(H, z, to_row):
    if to_row:
        return mass(reversed(H), z)
    ans = 0
    for d, n in H:
        x = min(n, z // d) if d else n
        z -= x * d
        ans += x
        if x < n:
            break
    return ans


def floors(adj, size):
    # For each directed edge, compute the incoming zero count in two passes.
    todo, par = order(adj, ("r", 0))
    accum = {v: 0 for v in todo}
    incoming = {}
    for v in reversed(todo):
        for u, H in adj[v]:
            if u == par[v]:
                continue
            z = zero_edge(H, min(size[u], accum[u]), v[0] == "r")
            incoming[u, v] = z
            accum[v] += z
    for v in todo:
        for u, H in adj[v]:
            if u == par[v]:
                continue
            z = zero_edge(H, min(size[v], accum[v] - incoming[u, v]), u[0] == "r")
            accum[u] += z
    return {v: max(0, size[v] - accum[v]) for v in todo}


@lru_cache(None)
def partitions(w):
    # Ascending parts. No recursion in the number of parts.
    out = []
    stack = [(w, 1, ())]
    while stack:
        t, lo, a = stack.pop()
        if not t:
            out.append(a)
        else:
            for i in range(lo, t + 1):
                stack.append((t - i, i, a + (i,)))
    return tuple(out)


@lru_cache(None)
def targets(s):
    return tuple((e, tuple(x + 1 for x in a)) for e in range(s + 1) for a in partitions(e))


def add(a, b):
    return tuple(sorted(a + b))


def excess(p):
    return sum(p) - len(p)


def heavy(p):
    return tuple(a for a in p if a > 1)


@lru_cache(None)
def splits(P, mode):
    entries = {((), ())}
    for v, n in Counter(P).items() if mode == "copy" else [(v, 1) for v in P]:
        if mode == "copy":
            opts = [((v,) * len(g), g) for g in partitions(n)]
        elif mode == "sum":
            opts = [(g, (len(g),)) for g in partitions(v)]
        elif mode == "multiply":
            opts = [((a,), (v // a,)) for a in range(1, v + 1) if v % a == 0]
        else:
            raise ValueError(mode)
        entries = {(add(p, a), add(q, b)) for p, q in entries for a, b in opts}
    return tuple(sorted(entries))


def reserve(H, needs):
    # Smallest adequate capacity, one iteration per heavy request or run.
    unused = []
    pad = i = 0
    for d, n in H:
        while n and i < len(needs) and d >= needs[i]:
            pad += d - needs[i]
            n -= 1
            i += 1
        if n:
            unused.append((d, n))
    if i == len(needs):
        return tuple(unused), pad


def unit_pad(H, u, z):
    # Cost in zero rows for u unit bins plus z all-zero bins.
    total = 0
    left = []
    for d, n in H:
        if d and u:
            k = min(n, u)
            u -= k
            n -= k
            total += k * (d - 1)
        if n:
            left.append((d, n))
    if u or z > sum(n for d, n in left):
        return None
    return total + mass(left, z)


def cut_runs(H, n):
    a = []
    b = []
    for d, c in H:
        k = min(n, c)
        if k:
            a.append((d, k))
        if k < c:
            b.append((d, c - k))
        n -= k
    if n:
        raise ValueError("too few slots")
    return a, b


def loss_set(H, cut, w):
    # Selected count and total displacement, for runs on one side of a cut.
    states = {(0, 0)}
    for d, n in H:
        x = abs(d - cut)
        if x > w:
            continue
        states = {
            (k + i, p + i * x)
            for k, p in states
            for i in range(min(n, w - k, (w - p) // x if x else w) + 1)
        }
    return states


def unit_capacity(H, a, u, z):
    """a zero keys, u unit keys. Require at least z zero copies.
    Maximize unit copies. Return -1 if infeasible. Complexity depends
    on the mass slack w, bounded by the deficit at the caller."""
    first, rest = cut_runs(reversed(H), a)
    A = sum(d * n for d, n in first)
    if A < z:
        return -1
    second, _ = cut_runs(rest, u)
    initial = sum(d * n for d, n in second)
    w = A - z
    if not first or not second or w == 0:
        return initial
    cut = first[-1][0]
    L = loss_set(first, cut, w)
    R = loss_set(second, cut, w)
    return initial + max(x + y for i, x in L for j, y in R if i == j and x + y <= w)


# A profile is (maximum_zeros, {(deficit,heavy_tuple):max_units}).
# Missing entries have no witness with more designated slots than maximum_zeros.
def save(T, r, P, u):
    if u >= 0 and u + len(P) > r:
        T[r, P] = max(u, T.get((r, P), -1))


def multiply(A, B, n, s):
    a, X = A
    b, Y = B
    if a + b >= n:
        return n, {}
    T = {}
    for e, P in targets(s):
        if len(P) > n:
            continue
        for l, r in splits(P, "multiply"):
            L, R = heavy(l), heavy(r)
            i = len(P) - len(L)
            j = len(P) - len(R)
            for d in range(min(s - e, a) + 1):
                u = X.get((d, L), -1) - i
                if u < 0:
                    continue
                for f in range(min(s - e - d, b) + 1):
                    v = Y.get((f, R), -1) - j
                    save(T, d + f, P, min(u, v, n - (a + b - d - f) - len(P)))
    return a + b, T


def group(A, H, s):
    a, X = A
    b = zero_edge(H, a, False)
    n = sum(c for d, c in H)
    if b == n:
        return n, {}
    T = {}
    for e, P in targets(s):
        if len(P) > n:
            continue
        for child, req in splits(P, "sum"):
            Q = heavy(child)
            cost = excess(Q)
            alpha = len(child) - len(Q)
            fit = reserve(H, req)
            if fit is None:
                continue
            rem, pad = fit
            for f in range(min(s - cost, a) + 1):
                U = X.get((f, Q), -1) - alpha
                budget = a - f - pad
                if U < 0 or budget < 0:
                    continue
                for r in range(min(s - e, b) + 1):
                    z = b - r
                    lo = -1
                    hi = min(U, n - z - len(P)) + 1
                    while lo + 1 < hi:
                        mid = (lo + hi) // 2
                        price = unit_pad(rem, mid, z)
                        if price is not None and price <= budget:
                            lo = mid
                        else:
                            hi = mid
                    save(T, r, P, lo)
    return b, T


def replicate(A, H, s):
    a, X = A
    b = zero_edge(H, a, True)
    n = sum(d * c for d, c in H)
    if b == n:
        return n, {}
    T = {}
    for e, P in targets(s):
        if len(P) > n:
            continue
        for Q, req in splits(P, "copy"):
            fit = reserve(H, req)
            if fit is None:
                continue
            rem, _ = fit
            for f in range(min(s - excess(Q), a) + 1):
                U = X.get((f, Q), -1)
                if U < 0:
                    continue
                for r in range(min(s - e, b) + 1):
                    if f > r:
                        continue
                    z = b - r
                    # Any feasible slack satisfies 0 <= top(a-f,rem)-z <= r.
                    u = unit_capacity(rem, a - f, U, z)
                    save(T, r, P, u)
    return b, T


def evaluate(adj, size, root, s):
    todo, par = order(adj, root)
    tables = {}
    for v in reversed(todo):
        n = size[v]
        a = None
        for u, h in adj[v]:
            if u == par[v]:
                continue
            m = (replicate if v[0] == "r" else group)(tables.pop(u), h, s)
            a = m if a is None else multiply(a, m, n, s)
        if a is None:
            a = (0, {(0, ()): n} if n else {})
        tables[v] = a
    return tables[root]


def near(ds, rs, s):
    if not isinstance(s, int) or s < 0:
        raise ValueError("nonnegative integer required")
    adj, size = graph(ds, rs)
    F = floors(adj, size)
    root = max(F, key=F.get)
    b = F[root]
    if not b:
        return 0, (0,)
    z, T = evaluate(adj, size, root, s)
    assert b == size[root] - z
    counts = {b + r + excess(P) for (r, P), u in T.items() if u + len(P) + z - r == size[root]}
    return b, tuple(sorted(counts))


def minimum(ds, rs, s):
    b, counts = near(ds, rs, s)
    return b, min(counts, default=b + s + 1)


def clear():
    for f in (partitions, targets, splits):
        f.cache_clear()
