"""Try to falsify the whole tree algorithm by solving the original row-slot
problem using Boolean exact cardinality constraints, independently of the DP."""

import z3 as z
import random
import sys
import json
import math
from pathlib import Path
from itertools import product
from collections import Counter
from cube import near


def exactly(xs, k):
    if k < 0 or k > len(xs):
        return z.BoolVal(False)
    return z.PbEq([(x, 1) for x in xs], k)


def formula(ds, rs):
    s = z.Solver()
    s.set(timeout=3500, random_seed=781)
    slots = {}
    seen = set()
    for t, (n, cols) in enumerate(rs):
        for ind, (x, H) in enumerate(cols.items()):
            a = [[z.Bool(f"t{t}_x{x}_i{i}_v{j}") for j in range(ds[x])] for i in range(n)]
            for row in a:
                s.add(exactly(row, 1))
            cnt = list(zip(*a))
            # Relabel the domain on its first incidence and sort table slots by
            # their first column. These independent symmetries preserve counts.
            if x not in seen:
                for line, k in zip(cnt, [d for d, r in H for _ in range(r)]):
                    s.add(exactly(line, k))
            else:
                for d, r in H:
                    s.add(exactly([exactly(line, d) for line in cnt], r))
            if not ind:
                for L, R in zip(a, a[1:]):
                    for j in range(1, len(L)):
                        s.add(z.Implies(L[j], z.Or(*R[j:])))
            seen.add(x)
            slots[t, x] = a
    eq = []
    for x in ds:
        T = [t for t, (_, c) in enumerate(rs) if x in c]
        for t in T[1:]:
            i = T[0]
            same = [
                [z.Or(*[z.And(u, v) for u, v in zip(a, b)]) for b in slots[t, x]]
                for a in slots[i, x]
            ]
            eq.append((i, t, same))
    match = [
        z.And(*[tab[a[i]][a[t]] for i, t, tab in eq])
        for a in product(*(range(n) for n, _ in rs))
    ]
    return s, match


def cases():
    rng = random.Random(740019)
    forms = [
        [(0,), (0,), (0,)],
        [(0,), (0, 1), (1,), (0,)],
        [(0,), (0, 1, 2), (1,), (2,)],
        [(0,), (0, 1), (1, 2), (2,), (1,)],
        [(0, 1), (1,), (0,), (1,), (0,)],
        [(0,), (0, 1), (1, 2), (2, 3), (3,)],
    ]
    for j in range(144):
        T = forms[j % len(forms)].copy()
        rng.shuffle(T)
        while True:
            ds = {x: rng.choice([2, 2, 3, 3, 4]) for x in sorted(set().union(*T))}
            rs = []
            for cols in T:
                n = rng.randint(2, 5 if len(T) < 5 else 4)
                C = {}
                for x in cols:
                    k = ds[x]
                    if j % 4 and k <= n:
                        f = [1] * k
                    else:
                        f = [0] * k
                    for i in range(n - sum(f)):
                        f[rng.randrange(k)] += 1
                    C[x] = tuple(sorted(Counter(f).items()))
                rs.append((n, C))
            if math.prod(n for n, c in rs) <= 450:
                break
        yield ds, rs, 5 + (j % 4)


def run(out):
    R = Counter()
    detail = []
    for j, (ds, rs, h) in enumerate(cases()):
        b, A = near(ds, rs, h)
        S, M = formula(ds, rs)
        R["instances"] += 1
        R["positive_floor"] += bool(b)
        R["with_zero_degrees"] += any(H[0][0] == 0 for _, cols in rs for H in cols.values())
        R["tuple_slots"] += len(M)
        R["nonconsecutive"] += len(A) > 1 and max(A) - min(A) + 1 != len(A)
        verdict = []
        # Exclude every count below b in one question. For b=0 only ask
        # for the existence of a zero join since this is the API contract.
        for k in list(range(b - 1, b + h + 1)) if b else [0]:
            test = z.PbLe([(m, 1) for m in M], k) if k < b else exactly(M, k)
            ans = S.check(test)
            if ans == z.unknown:
                S.set(timeout=30000)
                ans = S.check(test)
            assert ans != z.unknown and (ans == z.sat) == (k in A), (j, ds, rs, b, A, k, ans)
            R[str(ans)] += 1
            verdict.append(str(ans))
        detail.append(dict(domains=ds, relations=rs, slack=h, b=b, attainable=A, z3=verdict))
        if j % 24 == 23:
            print(j, R, flush=True)
    (out / "smt.json").write_text(
        json.dumps(dict(z3=z.get_version_string(), counts=R, tests=detail), indent=1)
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    run(Path(sys.argv[1]))
