"""Search the small reduced-cost cells for an integer optimum if the first LP leaves a gap."""

from math import prod
import json
from job_solve import replay_directory
from certify import key
from job_check import verify
import numpy as np
from scipy.sparse import csc_matrix
from scipy.optimize import milp, Bounds, LinearConstraint
import warnings


def close_gap(H, r):
    if r["up"] == r["lo"] or not r.get("dual"):
        return r
    D, P = r["dual"]
    dims = list(map(len, H))
    marg = np.array([k for h in H for x, k in h])
    off = np.cumsum([0] + dims[:-1])
    vals = np.array([x for h in H for x, k in h])
    gap = D * r["lo"] - sum(t * int(k) for t, k in zip(P, marg))
    assert 0 <= gap < D and D * prod(h[-1][0] for h in H) + sum(abs(t) for t in P) < 2**63
    j = min(range(1, len(dims)), key=lambda j: abs(prod(dims[:j]) - prod(dims[j:])))

    def groups(a, b):
        I = np.array(np.unravel_index(np.arange(prod(dims[a:b])), dims[a:b])).T + off[a:b]
        return vals[I].prod(axis=1), np.array(P, dtype=np.int64)[I].sum(axis=1)

    x, u = groups(0, j)
    y, v = groups(j, len(dims))
    cols = []
    costs = []
    step = max(1, 800000 // len(y))
    for i in range(0, len(x), step):
        R = D * x[i : i + step, None] * y - v - u[i : i + step, None]
        assert R.min() >= 0
        a, b = np.where(R <= gap + 5 * D)
        cols.extend(((i + a) * len(y) + b).tolist())
        costs.extend(R[a, b].tolist())
    for limit in [gap, gap + D, gap + 5 * D]:
        take = np.array(costs) <= limit
        ids = np.array(cols, dtype=np.int64)[take]
        print("candidate cells", len(ids), flush=True)
        if not len(ids):
            continue
        I = np.array(np.unravel_index(ids, dims)).T + off
        A = csc_matrix(
            (np.ones(I.size), I.ravel(), np.arange(0, I.size + 1, len(dims))),
            shape=(len(marg), len(ids)),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = milp(
                np.array(costs)[take] / D,
                integrality=1,
                bounds=Bounds(0, np.inf),
                constraints=[LinearConstraint(A, marg, marg)],
                options={"time_limit": 40, "threads": 1},
            )
        if res.x is None:
            continue
        counts = np.rint(res.x).astype(np.int64)
        U = sum(int(k) * int(x) for k, x in zip(counts, vals[I].prod(axis=1)))
        if U < r["up"]:
            r.update(up=U, primal=[[int(i), int(k)] for i, k in zip(ids, counts) if k])
            verify(H, r)
        if r["lo"] == r["up"]:
            break
    print(r["query"], r["lo"], r["up"], flush=True)
    return r


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    out = replay_directory()
    path = out / "proofs.jsonl"
    R = list(map(json.loads, path.read_text().splitlines()))
    Z = list(map(json.loads, (out / "catalogs.jsonl").read_text().splitlines()))
    for r in R:
        H = key([h for h in Z[r["query"] - 1]["H"] if len(h) > 1])
        close_gap(H, r)
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in R))
