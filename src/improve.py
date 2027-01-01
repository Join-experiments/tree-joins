import json
from witness import here, pool, vw
import numpy as np
from itertools import combinations


def improve(r):
    H = r["H"]
    d = list(map(len, H))
    freq = [np.array([k for k, x in h]) for h in H]
    p = len(H)
    v = np.repeat([i for i, k in r["primal"]], [k for i, k in r["primal"]])
    initial = np.array(np.unravel_index(v, d))
    best = r["up"]
    result = r.copy()
    rng = np.random.default_rng(657)
    groups = [
        (list(I), sorted(set(range(p)) - set(I)))
        for n in range(1, p // 2 + 1)
        for I in combinations(range(p), n)
        if n * 2 < p or 0 in I
    ]
    for attempt in range(5):
        X = initial.copy()
        if attempt:
            for row in X:
                rng.shuffle(row)
        V = np.array([x[y] for x, y in zip(freq, X)])
        bound = 10**24
        for sweep in range(18):
            rng.shuffle(groups)
            for A, B in groups:
                a = V[A].prod(axis=0)
                b = V[B].prod(axis=0)
                U = np.argsort(a)
                W = np.argsort(b)[::-1]
                perm = np.empty_like(W)
                perm[U] = W
                V[B] = V[B][:, perm]
                X[B] = X[B][:, perm]
            cost = int(V.prod(axis=0).sum())
            assert cost <= bound
            if cost < best:
                best = cost
                ind, count = np.unique(np.ravel_multi_index(tuple(X), d), return_counts=True)
                result.update(up=cost, primal=[[int(i), int(k)] for i, k in zip(ind, count)])
                vw.check(result)
            if cost == bound:
                break
            bound = cost
    return result


if __name__ == "__main__":
    out = here / "improved"
    out.mkdir(exist_ok=True)
    for i, r in enumerate(pool()):
        if r["lo"] == r["up"] or (here / "found" / f"{i}.json").exists():
            continue
        for name in ("more", "polished"):
            path = here / name / f"{i}.json"
            if path.exists():
                r = json.loads(path.read_text())
        if r["lo"] == r["up"]:
            continue
        z = improve(r)
        print(i, r["lo"], r["up"], z["up"], flush=True)
        if z["up"] < r["up"]:
            (out / f"{i}.json").write_text(json.dumps(z))
