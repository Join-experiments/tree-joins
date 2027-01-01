"""Rebuild the two-key partition census for slacks 0 through 6."""

import sys
import hashlib
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
from stats import loader, queries, reduce_join
from bridge_bounds import compute
from stars import hist
from reduce_star import reduction


root = Path(__file__).resolve().parent.parent


def main(data, out):
    for line in csv.DictReader((root / "data/inputs.csv").open()):
        assert hashlib.sha256((data / line["name"]).read_bytes()).hexdigest() == line["sha256"]
    get = loader(data)
    cases = []
    seen = set()
    counts = Counter()
    whole = []
    for typ, i, par, y, atoms in queries(data):
        if len(atoms) < 4 or not any(len(c) == 2 for _, _, c in atoms):
            continue
        br, g = get(atoms)
        X, _ = reduce_join(br, g)
        if not len(X[0]):
            continue
        full = typ == "full" and atoms not in seen
        seen.add(atoms)

        def parts():
            yield -1, 0, -1, None
            if full:
                for ax in [0, 1]:
                    h = (X[ax] * 2654435761) & 0xFFFFFFFF
                    for width in range(6, 11):
                        ids = h >> (32 - width)
                        perm = np.argsort(ids)
                        for J in np.split(perm, np.nonzero(np.diff(ids[perm]))[0] + 1):
                            if len(J):
                                yield ax, width, int(ids[J[0]]), J

        for ax, width, idx, J in parts():
            x = X if J is None else tuple(t[J] for t in X)
            m = len(x[0])
            if J is not None:
                counts["buckets"] += 1
                if m < 3:
                    continue
                counts["eligible"] += 1
            sides = []
            ds = {}
            rs = []
            bridge = {}
            live = []
            for k in range(2):
                deg = Counter(x[k].tolist())
                d = sorted(deg.values())
                ds[k] = len(d)
                bridge[k] = hist(d)
                live.append(set(deg))
                fs = sorted(sorted(col[u] for u in deg) for col in g[k])
                sides.append((d, fs))
                for f in fs:
                    rs.append((sum(f), {k: hist(f)}))
            rs.insert(0, (m, bridge))
            B = m + sum(sum(f) - len(f) for d, F in sides for f in F)
            b, l, u = compute(sides)
            assert b <= B <= l <= u
            if J is None:
                whole.append([typ, i, b, B, l, u])
                continue
            if l == u:
                counts["met"] += 1
                continue
            if l > B + 6:
                counts["excluded"] += 1
                continue
            simp = reduction(x, g, live)
            if simp:
                counts["reducible"] += 1
                continue
            counts["open"] += 1
            cases.append(
                dict(
                    query=i,
                    axis=ax,
                    width=width,
                    bucket=idx,
                    ds=ds,
                    rs=rs,
                    b=b,
                    B=B,
                    lo=l,
                    up=u,
                )
            )
        if full and i % 5 == 0:
            print(i, counts, flush=True)
    assert counts["buckets"] == 149025 and len(whole) == 734
    print(counts, len(cases), len(whole), min(l - B for _, _, b, B, l, u in whole if l != u))
    out.write_text(
        json.dumps(dict(counts=counts, whole=whole, cases=cases), separators=(",", ":"))
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    main(*map(Path, sys.argv[1:]))
