"""One-key minima. Caller gives per-column positive frequency histograms and common count c.
Truncation and the forced overlap solver never iterate over the encoded population.
All objective values and comparisons use integers or exact fractions.
"""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product, permutations
from math import prod


def prefix(freqs, c):
    out = []
    for v, n in freqs:
        if not v:
            continue
        t = min(c, n)
        if t:
            out.append((v, t))
        c -= t
        if not c:
            break
    assert not c
    return tuple(out)


def align(a, b):  # a increasing, b decreasing, pair by run boundaries
    i = j = 0
    x, y = a[0][1], b[0][1]
    ans = 0
    while i < len(a) and j < len(b):
        t = min(x, y)
        ans += a[i][0] * b[j][0] * t
        x -= t
        y -= t
        if not x:
            i += 1
            if i < len(a):
                x = a[i][1]
        if not y:
            j += 1
            if j < len(b):
                y = b[j][1]
    assert i == len(a) and j == len(b)
    return ans


def data(columns, c):
    m = prod(a[0][0] for a in columns)
    r = sum(c - a[0][1] for a in columns)
    q = max(0, r - c)
    base = c * m
    pivot = base
    for a in columns:
        z = (m // a[0][0]) * sum((x - a[0][0]) * n for x, n in a[1:])
        base += z
        pivot = max(pivot, c * m + z)
    return m, q, base, pivot


def pairbound(columns, m, base):
    delta = [(a[0][0], [(x - a[0][0], n) for x, n in a]) for a in columns if len(a) > 1]
    return base + sum(
        (m // u // v) * align(a, b[::-1]) for (u, a), (v, b) in combinations(delta, 2)
    )


def loss(items, m):  # exact cost above constant and linear terms
    mul = m
    linear = m
    for _, x, lo in items:
        mul = mul // lo * x
        linear += (x - lo) * (m // lo)
    return mul - linear


def subset_residual(columns, q, m):
    """Single-exponential algorithm. Try prefix lengths, then subset DP.
    Separate from the small-q search used for the bucket experiments."""
    if not q:
        return 0
    colors = sorted(
        (Fraction(a[1][0], a[0][0]), i) for i, a in enumerate(columns) if len(a) > 1
    )[: 2 * q]
    pools = []
    for _, i in colors:
        a = columns[i]
        marg = []
        for x, n in a[1:]:
            marg.extend([(i, x, a[0][0])] * min(n, q - len(marg)))
            if len(marg) == q:
                break
        pools.append(tuple(marg))
    best = None

    def dp(items, k):
        n = len(items)
        table = {(0, 0): 0}
        groups = {}
        for b in range(1, 1 << n):
            t = b.bit_count()
            if t < 2 or t > q + 1:
                continue
            g = [x for j, x in enumerate(items) if (b >> j) & 1]
            if len({x[0] for x in g}) == t:
                groups[b] = loss(g, m)
        for b in range(1, 1 << n):
            p = b & -b
            sub = b
            while sub:
                if (sub & p) and sub in groups:
                    rem = b ^ sub
                    for j in range(1, min(k, b.bit_count() // 2) + 1):
                        if (rem, j - 1) in table:
                            val = table[rem, j - 1] + groups[sub]
                            table[b, j] = min(table.get((b, j), val), val)
                sub = (sub - 1) & b
        return table.get(((1 << n) - 1, k))

    pending = [(0, ())]
    while pending:
        j, items = pending.pop()
        if j == len(pools):
            if len(items) <= q:
                continue
            val = dp(items, len(items) - q)
            if val is not None and (best is None or val < best):
                best = val
        else:
            a = pools[j]
            pending.extend(
                (j + 1, items + a[:k]) for k in range(min(2 * q - len(items), len(a)) + 1)
            )
    assert best is not None
    return best


def residual(columns, q, m):
    """Minimum interaction cost after q merges, above the linear bound.

    There are at most q groups of size at least two. Together they use at
    most 2q entries, and a column can contribute only once per group.
    An entry outside the first 2q columns by ratio can trade places with
    the cheapest singleton of an unused column among those 2q.
    """
    if not q:
        return 0
    colors = sorted(
        (Fraction(a[1][0], a[0][0]), i) for i, a in enumerate(columns) if len(a) > 1
    )[: 2 * q]
    pool = []
    for _, i in colors:
        a = columns[i]
        remaining = q
        for x, n in a[1:]:
            take = min(remaining, n)
            pool.extend([(i, x, a[0][0])] * take)
            remaining -= take
            if not remaining:
                break

    # Start with singleton items. Pick the first item, ignore it or form
    # its complete nontrivial block. Each k-block consumes k-1 merges.
    @lru_cache(None)
    def solve(a, t):
        if t == 0:
            return 0
        if len(a) <= t:
            return None
        v = a[0]
        best = solve(a[1:], t)
        groups = {}
        for w in a[1:]:
            if w[0] != v[0]:
                groups.setdefault(w[0], set()).add(w)
        for k in range(1, min(t, len(groups)) + 1):
            for G in combinations(groups.values(), k):
                for peers in product(*G):
                    z = loss((v,) + peers, m)
                    if best is not None and z >= best:
                        continue
                    rem = list(a[1:])
                    for w in peers:
                        rem.remove(w)
                    b = solve(tuple(rem), t - k)
                    if b is not None and (best is None or z + b < best):
                        best = z + b
        return best

    ans = solve(tuple(pool), q)
    solve.cache_clear()
    assert ans is not None
    return ans


def solve_star(histograms, c, max_q=3):
    """Return optimum (None if q is beyond budget and >2 columns vary) and lower bounds."""
    if not c:
        return dict(minimum=0, q=0, pivot=0, linear=0, pair=0, vary=0)
    cols = [prefix(a, c) for a in histograms]
    m, q, base, pivot = data(cols, c)
    v = sum(len(a) > 1 for a in cols)
    pair = pairbound(cols, m, base)
    lo = pair if v <= 2 else (base + residual(cols, q, m) if q <= max_q else None)
    assert lo is None or lo >= pair >= base >= pivot
    return dict(minimum=lo, q=q, pivot=pivot, linear=base, pair=pair, vary=v)


def hist(seq):
    return tuple(sorted(Counter(seq).items()))


def brute(cols):
    """Independent oracle. Enumerate all but the final permutation, optimize last by rearrangement."""
    a = sorted(cols, key=lambda x: len(set(x)), reverse=True)
    best = None
    for p in product(*(set(permutations(x)) for x in a[2:])):
        b = sorted(prod(row) for row in zip(a[0], *p))
        v = sum(x * y for x, y in zip(b, sorted(a[1], reverse=True)))
        if best is None or v < best:
            best = v
    return best
