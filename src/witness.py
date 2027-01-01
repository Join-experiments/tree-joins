"""Seek integer witnesses for unresolved one-key catalogs. Read the initial prices from search/."""

from pathlib import Path
import os
import math
import json
import time
import warnings

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
here = Path("search")
import verify_workload as vw
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix


def pool():
    return [
        json.loads(l)
        for f in sorted(here.glob("price_*.jsonl"))
        for l in f.read_text().splitlines()
    ]


def tight(r):
    H = r["H"]
    d = list(map(len, H))
    D, P = r["dual"]
    offset = np.cumsum([0] + d[:-1])
    marg = np.array([k for h in H for v, k in h])
    gap = D * r["lo"] - sum(t * int(k) for t, k in zip(P, marg))
    assert 0 <= gap < D and D * math.prod(h[-1][0] for h in H) + sum(abs(t) for t in P) < 2**63
    freq = np.array([v for h in H for v, k in h])
    prices = np.array(P, dtype=np.int64)
    j = min(range(1, len(d)), key=lambda j: abs(math.prod(d[:j]) - math.prod(d[j:])))

    def half(a, b):
        I = np.array(np.unravel_index(np.arange(math.prod(d[a:b])), d[a:b])).T + offset[a:b]
        return np.prod(freq[I], axis=1), prices[I].sum(axis=1)

    x, u = half(0, j)
    y, v = half(j, len(d))
    cs = []
    rs = []
    step = max(1, 500000 // len(y))
    for i in range(0, len(x), step):
        R = (D * x[i : i + step, None]) * y - v - u[i : i + step, None]
        assert R.min() >= 0
        a, b = np.where(R <= gap)
        cs.extend(((i + a) * len(y) + b).tolist())
        rs.extend(R[a, b].tolist())
    return np.array(cs, dtype=np.int64), np.array(rs, dtype=np.int64), gap, marg, d, offset


def seek(r, limit):
    cs, rs, gap, marg, d, offset = tight(r)
    sub = np.array(np.unravel_index(cs, d)).T + offset
    mat = csc_matrix(
        (np.ones(sub.size), sub.ravel(), np.arange(0, sub.size + 1, len(d))),
        shape=(len(marg), len(cs)),
    )
    cons = [LinearConstraint(mat, marg, marg)]
    if gap:
        cons.append(LinearConstraint(rs, gap, gap))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ans = milp(
            np.zeros(len(cs)),
            integrality=1,
            bounds=Bounds(0, np.inf),
            constraints=cons,
            options={"time_limit": limit, "threads": 1},
        )
    if ans.x is None:
        return None, len(cs), ans.status
    z = np.rint(ans.x).astype(np.int64)
    proof = dict(r, primal=[[int(i), int(t)] for i, t in zip(cs, z) if t], up=r["lo"])
    vw.check(proof)
    return proof, len(cs), ans.status


if __name__ == "__main__":
    out = here / "found"
    out.mkdir(exist_ok=True)
    start = time.time()
    for i, r in enumerate(pool()):
        if r["lo"] == r["up"] or not r.get("dual"):
            continue
        target = out / f"{i}.json"
        if target.exists():
            continue
        z, n, status = seek(r, 1.5)
        print(i, n, status, round(time.time() - start, 2), flush=True)
        if z:
            target.write_text(json.dumps(z))
