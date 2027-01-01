import json
import math
import warnings
from witness import here, pool, vw
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


def polish(r):
    H = r["H"]
    d = list(map(len, H))
    D, P = r["dual"]
    offset = np.cumsum([0] + d[:-1])
    marg = np.array([k for h in H for v, k in h])
    gap = D * r["lo"] - sum(t * int(k) for t, k in zip(P, marg))
    assert 0 <= gap < D and D * math.prod(h[-1][0] for h in H) + sum(abs(t) for t in P) < 2**63
    freq = np.array([x for h in H for x, k in h])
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
        a, b = np.where(R <= gap + 6 * D)
        cs.extend(((i + a) * len(y) + b).tolist())
        rs.extend(R[a, b].tolist())
    cs = np.array(cs, dtype=np.int64)
    rs = np.array(rs, dtype=np.int64)
    best = dict(r)
    for width in [0, 1, 6]:
        take = rs <= gap + width * D
        cols = cs[take]
        costs = rs[take] / D
        if len(cols) > 65000:
            break
        sub = np.array(np.unravel_index(cols, d)).T + offset
        mat = csc_matrix(
            (np.ones(sub.size), sub.ravel(), np.arange(0, sub.size + 1, len(d))),
            shape=(len(marg), len(cols)),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = milp(
                costs,
                integrality=1,
                bounds=Bounds(0, np.inf),
                constraints=[LinearConstraint(mat, marg, marg)],
                options={"time_limit": 1.8, "threads": 1},
            )
        if sol.x is None:
            continue
        z = np.rint(sol.x).astype(np.int64)
        up = sum(int(t) * int(w) for t, w in zip(z, np.prod(freq[sub], axis=1)))
        if up < best["up"]:
            best.update(primal=[[int(i), int(t)] for i, t in zip(cols, z) if t], up=up)
            vw.check(best)
        if up == r["lo"]:
            break
    return best


if __name__ == "__main__":
    out = here / "polished"
    out.mkdir(exist_ok=True)
    for i, r in enumerate(pool()):
        if r["lo"] == r["up"] or (here / "found" / f"{i}.json").exists():
            continue
        path = here / "more" / f"{i}.json"
        if path.exists():
            r = json.loads(path.read_text())
        if not r.get("dual") or r["up"] == r["lo"]:
            continue
        if (out / f"{i}.json").exists():
            continue
        z = polish(r)
        print(i, r["lo"], r["up"], z["up"], flush=True)
        if z["up"] < r["up"]:
            (out / f"{i}.json").write_text(json.dumps(z))
