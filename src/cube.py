"""Minimum join counts above the support floor with two directions of marks.
The budget is the difference between the row limit and the support floor.
Uses only graph and run helpers from excess.py. No population expansion.
State (d,P,Q,c) -> U, names as in the proof. All comparisons exact."""

from functools import lru_cache
from collections import Counter
from excess import graph, order, floors, zero_edge, cut_runs, add


def charge(P, Q, c):
    return sum(p * (p - 1) for p in P) + c - sum(Q)


def allowed(P, Q, c, s):
    return ((not Q and c == 0) or (Q and sum(q * (q + 1) for q in Q) <= c)) and charge(
        P, Q, c
    ) <= s


def save(out, Z, n, d, P, Q, c, u, s):
    if not 0 <= d <= min(Z, s) or not allowed(P, Q, c, s):
        return
    u = min(u, n - (Z - d) - len(P) - len(Q))
    if u < 0 or u + len(P) + len(Q) <= d:
        return
    k = (d, P, Q, c)
    out[k] = max(u, out.get(k, -1))


def remove(a, x):
    j = a.index(x)
    return a[:j] + a[j + 1 :]


@lru_cache(None)
def shapes(s):
    # Enumerate multisets whose sum of squared weights is at most s.
    def multisets(budget, lo, kind):
        stack = [(budget, lo, ())]
        while stack:
            b, x, a = stack.pop()
            yield a, b
            while True:
                cost = x * (x - kind)
                if cost > b:
                    break
                stack.append((b - cost, x, a + (x,)))
                x += 1

    return tuple((P, Q) for P, b in multisets(s, 2, 1) for Q, _ in multisets(b, 1, 0))


@lru_cache(None)
def subhist(P):
    states = [((), ())]
    for x, t in Counter(P).items():
        states = [(a + (x,) * j, b + (x,) * (t - j)) for a, b in states for j in range(t + 1)]
    return states


def pair_options(x, y, s):
    # Positive = upward value (including 1). Negative = downward coefficient.
    if x < 0 and y < 0:
        return
    if min(x, y) < 0:
        a, b = min(x, y), max(x, y)
        if (-a) % b == 0:
            yield (), ((-a) // b,), 0
    else:
        t = x * y
        if t * (t - 1) <= s:
            yield (t,), (), 0
        for q in range(1, min(t - 1, s // (t - 1)) + 1):
            yield (), (q,), q * t


@lru_cache(maxsize=10000)
def paired(A, B, s):
    # Pair each exception with a unit or an exception on the other side.
    # At least one input is exceptional in every processed position.
    todo = {(A, B, 0, 0, (), (), 0)}
    done = set()
    while todo:
        nxt = set()
        for a, b, i, j, P, Q, c in todo:
            if not a and not b:
                done.add((i, j, P, Q, c))
                continue
            if a:
                choices = (
                    (a[0], y, a[1:], remove(b, y) if y != 1 else b, i, j + (y == 1))
                    for y in (1, *set(b))
                )
            else:
                choices = [(1, b[0], a, b[1:], i + 1, j)]
            for x, y, r, t, ii, jj in choices:
                for p, q, cost in pair_options(x, y, s):
                    X, Y = add(P, p), add(Q, q)
                    if sum(v * (v - 1) for v in X) + sum(v * v for v in Y) > s:
                        continue
                    if c + cost > 2 * s:
                        continue
                    nxt.add((r, t, ii, jj, X, Y, c + cost))
        todo = nxt
    return tuple(done)


def multiply(A, B, n, s):
    a, F = A
    b, G = B
    Z = a + b
    out = {}
    assert Z < n
    for (d, L, R, c), u in F.items():
        for (f, X, Y, h), v in G.items():
            if d + f > s or c + h > 2 * s:
                continue
            for i, j, P, Q, cost in paired(
                L + tuple(-x for x in R), X + tuple(-x for x in Y), s
            ):
                if i > u or j > v:
                    continue
                for r in range(d + f, min(s, Z) + 1):
                    save(out, Z, n, r, P, Q, c + h + cost, min(u - i, v - j), s)
    return Z, out


@lru_cache(maxsize=50000)
def packets(P, Q, x, s):
    # Group a submultiset of child prices into one parent bin.
    # x>0 is the target upward sum. x<0 is a downward coefficient.
    out = []
    for sub, p in subhist(P):
        if x > 0:
            alpha = x - sum(sub)
            if alpha >= 0:
                out.append((p, Q, alpha, len(sub) + alpha, 0))
        else:
            y = -x
            for k in range(Q.count(y) + 1):
                q = Q
                for _ in range(k):
                    q = remove(q, y)
                for alpha in range(2 * s // y - sum(sub) + 1):
                    size = len(sub) + alpha + k
                    # With no hidden row the whole bin sum is known. A hidden
                    # row already has true value strictly greater than y.
                    if size and (k or sum(sub) + alpha > y):
                        out.append((p, q, alpha, size, y * (alpha + sum(sub))))
    return tuple(out)


def minput(T, k, v):
    if k not in T or v < T[k]:
        T[k] = v


def maxput(T, k, v):
    if k not in T or v > T[k]:
        T[k] = v


def grouped_costs(H, z, u, L, R, c, U, zeros, P, Q, s):
    # Return all achievable total downward charges, for fixed ordinary bins.
    if U < u:
        return set()
    first, h = cut_runs(H, z)
    pad = sum(d * k for d, k in first)
    if pad > zeros:
        return set()
    h = [(d, k) for d, k in h if d]
    if sum(k for d, k in h) < u + len(P) + len(Q):
        return set()
    unit_bins, h = cut_runs(h, u)
    pad += sum((d - 1) * k for d, k in unit_bins)
    if pad > zeros:
        return set()
    bins = P + tuple(-x for x in Q)
    if not bins:
        return {0} if not L and not R and c == 0 else set()
    T = {(L, R, bins, 0, c): pad}
    for d, k in h:
        # Skipping equal bins is implicit.
        cur = T
        allstates = dict(T)
        for _ in range(min(k, len(bins))):
            nxt = {}
            for (l, r, rem, i, h0), price in cur.items():
                for x in set(rem):
                    for a, b, j, size, delta in packets(l, r, x, s):
                        if size > d or i + j > U - u or h0 + delta > 2 * s:
                            continue
                        cost = price + d - size
                        if cost > zeros:
                            continue
                        minput(nxt, (a, b, remove(rem, x), i + j, h0 + delta), cost)
            if not nxt:
                break
            for key, val in nxt.items():
                minput(allstates, key, val)
            cur = nxt
        T = allstates
    return {h0 for l, r, rem, i, h0 in T if not l and not r and not rem}


def group(A, H, s):
    a, T = A
    Z = zero_edge(H, a, False)
    n = sum(k for d, k in H)
    out = {}
    assert Z < n
    for (f, L, R, c), U in T.items():
        for P, Q in shapes(s):
            if not Q and R:
                continue
            if R and not set(R) <= set(Q):
                continue
            if len(Q) + len(P) > len(L) + len(R) + U:
                continue
            if sum(P) > sum(L) + U:
                continue
            if not Q and sum(L) > sum(P):
                continue
            for d in range(min(Z, s) + 1):
                z = Z - d
                hi = min(U, n - z - len(P) - len(Q))
                lo = max(0, d + 1 - len(P) - len(Q))
                if hi < lo:
                    continue

                def get(u):
                    return grouped_costs(H, z, u, L, R, c, U, a - f, P, Q, s)

                for target in get(lo):
                    if not allowed(P, Q, target, s):
                        continue
                    l = lo
                    r = hi + 1
                    while r - l > 1:
                        m = (l + r) // 2
                        if target in get(m):
                            l = m
                        else:
                            r = m
                    save(out, Z, n, d, P, Q, target, l, s)
    return Z, out


@lru_cache(maxsize=5000)
def emitted(x, s):
    # Possible live outputs of a single exceptional key, plus known cost.
    result = []
    for p, q in shapes(s):
        if not p and not q:
            continue
        if x < 0:
            if not p and sum(q) == -x:
                result.append((p, q, 0))
        elif all(y == x for y in p) and all(y < x for y in q):
            cost = x * sum(q)
            if charge(p, q, cost) <= s:
                result.append((p, q, cost))
    return tuple(result)


def emitted_run(rem, P, Q, c, avail, d, s):
    # For each residual state, report the number of special capacities used.
    cur = {(rem, P, Q, c)}
    for i in range(min(len(rem), avail) + 1):
        for entry in cur:
            yield entry, i
        if i == min(len(rem), avail):
            break
        nxt = set()
        for left, X, Y, h in cur:
            for x in set(left):
                for p, q, cost in emitted(x, s):
                    if len(p) + len(q) > d or h + cost > 2 * s:
                        continue
                    a, b = add(X, p), add(Y, q)
                    if sum(v * (v - 1) for v in a) + sum(v * v for v in b) > s:
                        continue
                    nxt.add((remove(left, x), a, b, h + cost))
        cur = nxt
        if not cur:
            break


def replicate(A, H, s):
    a, T = A
    Z = zero_edge(H, a, True)
    n = sum(d * k for d, k in H)
    out = {}
    assert Z < n
    for (f, L, R, c), U in T.items():
        zeros = a - f
        rem = L + tuple(-x for x in R)
        first, rest = cut_runs(reversed(H), zeros)
        second, _ = cut_runs(rest, U + len(rem))
        cut = first[-1][0] if first else 0
        top = sum(d * k for d, k in first)
        slack = top - Z + min(Z, s)
        if slack < 0:
            continue
        DP = {(rem, (), (), c, 0, 0, 0): 0}
        for tag, runs in [(0, first), (1, second)]:
            for d, k in runs:
                dist = abs(d - cut)
                nextdp = {}
                for (left, X, Y, h, i, j, w), u in DP.items():
                    # tag 0 = give up zero capacities, tag 1 = acquire them
                    swaps = min(k, slack - (j if tag else i))
                    if not first or not second:
                        swaps = 0
                    if dist:
                        swaps = min(swaps, (slack - w) // dist)
                    for m in range(swaps + 1):
                        avail = k - m if tag else m
                        ii = i + (0 if tag else m)
                        jj = j + (m if tag else 0)
                        for state, picked in emitted_run(left, X, Y, h, avail, d, s):
                            maxput(
                                nextdp, state + (ii, jj, w + m * dist), u + d * (avail - picked)
                            )
                DP = nextdp
        for (left, P, Q, h, i, j, w), u in DP.items():
            if left or i != j:
                continue
            for d in range(Z - top + w, min(s, Z) + 1):
                save(out, Z, n, d, P, Q, h, u, s)
    return Z, out


def evaluate(adj, size, root, s):
    nodes, par = order(adj, root)
    T = {}
    for v in reversed(nodes):
        n = size[v]
        a = None
        for u, h in adj[v]:
            if u == par[v]:
                continue
            b = (replicate if v[0] == "r" else group)(T.pop(u), h, s)
            a = b if a is None else multiply(a, b, n, s)
        T[v] = a if a is not None else (0, {(0, (), (), 0): n})
    return T[root]


def near(ds, rs, s):
    if type(s) != int or s < 0:
        raise ValueError("nonnegative integer required")
    adj, size = graph(ds, rs)
    F = floors(adj, size)
    root = max(F, key=F.get)
    b = F[root]
    if not b:
        return 0, (0,)
    Z, T = evaluate(adj, size, root, s)
    assert Z == size[root] - b
    counts = set()
    for (d, P, Q, c), u in T.items():
        if Z - d + u + len(P) + len(Q) != size[root] or any(q != 1 for q in Q):
            continue
        value = b + d + sum(P) - len(P) + c - len(Q)
        if value <= b + s:
            counts.add(value)
    return b, tuple(sorted(counts))


def minimum(ds, rs, s):
    b, X = near(ds, rs, s)
    return b, min(X, default=b + s + 1)
