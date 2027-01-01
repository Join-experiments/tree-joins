"""Pair-product separation for a full-support star. All final bounds checked with integers."""

import json
import sys
import time
import warnings
from math import prod
from pathlib import Path

from certify import key, seed
import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import linprog
from scipy.optimize import milp, Bounds, LinearConstraint


def split_axes(dims):
    p = len(dims)
    j = sorted(range(p), key=dims.__getitem__)
    return ([j[-1]], j[:-1]) if p == 3 else ([j[0], j[-1]], j[1:-1])


def envelope(x, t, p):
    # Minimize x*t-p over t sorted decreasing, using exact integer breakpoints.
    xs = []
    indices = []
    sl = []
    inc = []
    for i, (b, a) in enumerate(zip(t.tolist(), p.tolist())):
        if sl and sl[-1] == b:
            if inc[-1] >= a:
                continue
            xs.pop()
            indices.pop()
            sl.pop()
            inc.pop()
        while sl:
            # x >= ceil((a_old-a)/(b_old-b)).
            cross = -((a - inc[-1]) // (sl[-1] - b))
            if cross > xs[-1]:
                break
            xs.pop()
            indices.pop()
            sl.pop()
            inc.pop()
        if not sl:
            cross = 0
        xs.append(cross)
        indices.append(i)
        sl.append(b)
        inc.append(a)
    return np.asarray(indices)[np.searchsorted(xs, x, side="right") - 1]


def groups(dims, freq, offs):
    ans = []
    for g in split_axes(dims):
        ids = np.arange(prod(dims[i] for i in g))
        inds = np.asarray(np.unravel_index(ids, tuple(dims[i] for i in g))).T + offs[g]
        val = np.prod(freq[inds], axis=1)
        # Row-major cell numbers, separated by dimension.
        step = np.array([prod(dims[i + 1 :]) for i in g])
        col = (inds - offs[g]) @ step
        j = np.argsort(-val, kind="stable")
        ans.append((inds[j], val[j], col[j], g))
    return ans


def pricegroups(A, B, prices, scale):
    ia, a, ca, _ = A
    ib, b, cb, _ = B
    pa = prices[ia].sum(axis=1)
    pb = prices[ib].sum(axis=1)
    j = envelope(a, b * scale, pb)
    return a * b[j] * scale - pa - pb[j], ca + cb[j]


def correction(A, B, prices, scale, margins):
    v0, c0 = pricegroups(A, B, prices, scale)
    v1, c1 = pricegroups(B, A, prices, scale)
    assert min(v0) == min(v1)
    best = None
    motion = []
    nt = len(margins)
    for group, v, c in [(A, v0, c0), (B, v1, c1)]:
        for j in group[0].T:
            ids = np.unique(j)
            vmin = np.full(nt, 2**62, dtype="int64")
            np.minimum.at(vmin, j, v)
            P = prices.copy()
            P[ids] += vmin[ids]
            val = -(-sum(int(x) * int(y) for x, y in zip(P, margins)) // scale)
            if best is None or val > best[0]:
                best = val, P
            idx = np.flatnonzero((v < 0) & (v == vmin[j]))
            motion.append(c[idx[np.unique(j[idx], return_index=True)[1]]])
        idx = np.where(v < 0)[0]
        if len(idx) > nt:
            idx = idx[np.argpartition(v[idx], nt - 1)[:nt]]
        motion.append(c[idx])
    assert pricegroups(A, B, best[1], scale)[0].min() >= 0
    return best, np.unique(np.concatenate(motion))


def optimize(H, old, rounds=18, attempt_mip=True):
    if old["lo"] == old["up"]:
        return old
    dims = tuple(map(len, H))
    p = len(dims)
    offs = np.cumsum((0,) + dims)[:-1]
    nt = sum(dims)
    freq = np.array([x for h in H for x, k in h], dtype="int64")
    margins = np.array([k for h in H for x, k in h], dtype="int64")
    cells, _, _ = seed(H)
    A, B = groups(dims, freq, offs)
    cols = np.unique(np.r_[cells, [x for x, n in old["primal"]]]).astype(np.int64)
    z = old.copy()

    def tryint(X):
        k = np.rint(X).astype(np.int64)
        if np.all(k >= 0) and np.array_equal(ax @ k, margins):
            total = sum(int(c) * int(t) for c, t in zip(cost, k))
            if total < z["up"]:
                z.update(up=total, primal=[[int(x), int(y)] for x, y in zip(cols, k) if y])
            return True
        return False

    maxprod = prod(h[-1][0] for h in H)
    for it in range(1, rounds + 1):
        subs = np.asarray(np.unravel_index(cols, dims)).T + offs
        cost = np.prod(freq[subs], axis=1)
        ax = csc_matrix(
            (np.ones(len(cols) * p), subs.reshape(-1), np.arange(0, len(cols) * p + 1, p)),
            shape=(nt, len(cols)),
        )
        R = linprog(
            cost,
            A_eq=ax,
            b_eq=margins,
            bounds=(0, None),
            method="highs-ds",
            options={"threads": 1, "time_limit": 8},
        )
        if not R.success:
            break
        tryint(R.x)
        scale = 1000000
        while max(abs(R.eqlin.marginals)) * scale > 2**55 or maxprod * scale > 2**57:
            scale //= 10
        assert scale
        prices = np.rint(R.eqlin.marginals * scale).astype(np.int64)
        (lo, P), enter = correction(A, B, prices, scale, margins)
        if lo > z["lo"]:
            z.update(lo=lo, dual=(scale, P.tolist()))
        assert z["lo"] <= z["up"]
        z.update(reason="pairs", rounds=it)
        if z["lo"] == z["up"]:
            break
        new = np.union1d(cols, enter)
        if it == rounds or len(new) == len(cols):
            if attempt_mip:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = milp(
                        cost,
                        integrality=1,
                        bounds=Bounds(0, np.inf),
                        constraints=LinearConstraint(ax, margins, margins),
                        options={"time_limit": 0.35, "threads": 1},
                    )
                if result.x is not None:
                    tryint(result.x)
            break
        cols = new
    assert z["lo"] <= z["up"]
    return z


def runall(src, out, offset=0, step=1):
    start = time.time()
    with (out / f"price_{offset}.jsonl").open("w") as f:
        for i, line in enumerate((src / "proofs.jsonl").open()):
            if i % step != offset:
                continue
            old = json.loads(line)
            r = optimize(key(old["H"]), old)
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            if (i - offset) // step % 10 == 0:
                f.flush()
                print(
                    i, round(time.time() - start, 1), r["rounds"], r["lo"], r["up"], flush=True
                )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    runall(Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:]))
