"""Form anonymous degree lists on the union of filtered supports, before semijoins."""

from stats import queries, loader
from cube import graph, floors
from pathlib import Path
from collections import Counter
import json
import sys


def run(src, out):
    rows = []
    get = loader(src)
    for typ, i, parent, target, atoms in queries(src):
        if typ != "full":
            continue
        br, groups = get(atoms)
        F = [list(g) for g in groups]
        inc = [None] * len(F)
        if br is not None:
            for k in range(2):
                inc[k] = Counter(br[k].tolist())
                F[k].append(inc[k])
        ds = {k: len(set().union(*(set(a) for a in grp))) for k, grp in enumerate(F)}
        rs = []
        bridge = {}
        for k, grp in enumerate(F):
            for a in grp:
                n = sum(a.values())
                R = Counter(a.values())
                if len(a) < ds[k]:
                    R[0] = ds[k] - len(a)
                h = tuple(sorted(R.items()))
                if a is inc[k]:
                    bridge[k] = h
                else:
                    rs.append((n, {k: h}))
        if bridge:
            rs.append((len(br[0]), bridge))
        adj, size = graph(ds, rs)
        f = max(floors(adj, size).values())
        assert f <= target
        rows.append(
            dict(
                idx=i, branch=max(map(len, adj.values())) > 2, b=f, target=target, ds=ds, rs=rs
            )
        )
    (out / "unreduced.json").write_text(json.dumps(rows, separators=(",", ":")))
    a = [x["b"] for x in rows if x["branch"]]
    print(len(rows), len(a), a.count(0), min(x for x in a if x))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
