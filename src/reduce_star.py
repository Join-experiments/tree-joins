"""Reduce a two-key bridge with a single varying leaf on one side and unit
bridge degrees on the other side to a positive one-key assignment."""

from stats import queries, loader, reduce_join
from pathlib import Path
from math import prod
from collections import Counter
import sys
import json


def hist(a):
    return tuple(sorted(Counter(a).items()))


def zipruns(a, b):
    a = iter(a)
    b = iter(b)
    x, n = next(a)
    y, m = next(b)
    while True:
        k = min(n, m)
        yield x, y, k
        n -= k
        m -= k
        if not n:
            v = next(a, None)
            if v is None:
                assert not m and next(b, None) is None
                return
            x, n = v
        if not m:
            y, m = next(b)


def reduction(X, groups, sets):
    sides = []
    scale = 1
    for x, g, keys in zip(X, groups, sets):
        d = hist(Counter(x.tolist()).values())
        fs = []
        for a in g:
            h = hist(a[y] for y in keys)
            if len(h) == 1:
                scale *= h[0][0]
            else:
                fs.append(h)
        sides.append((d, fs))
    for z in range(2):
        u, F = sides[z]
        v, G = sides[1 - z]
        if not F:
            if len(v) == 1:
                scale *= v[0][0]
                lst = G
            else:
                lst = [v] + G
            return scale, tuple(sorted(lst)), sum(n for d, n in v)
        if len(F) == 1 and v == ((1, len(X[0])),):
            expanded = tuple((x, k * y) for x, y, k in zipruns(F[0], reversed(u)))
            tmp = Counter()
            for d, n in expanded:
                tmp[d] += n
            lst = G + [tuple(sorted(tmp.items()))]
            return scale, tuple(sorted(lst)), len(X[0])
    return None


def collect(src, out):
    load = loader(src)
    samples = []
    seen = {}
    cnt = Counter()
    for typ, i, parent, target, atoms in queries(src):
        if len(atoms) < 3:
            continue
        isbridge = any(len(c) == 2 for _, _, c in atoms)
        if isbridge and len(atoms) < 4:
            continue
        if atoms not in seen:
            bridge, g = load(atoms)
            X, sets = reduce_join(bridge, g)
            if not sets[0]:
                seen[atoms] = None
            elif isbridge:
                seen[atoms] = reduction(X, g, sets)
            else:
                f = [hist(a[y] for y in sets[0]) for a in g[0]]
                scale = prod(h[0][0] for h in f if len(h) == 1)
                seen[atoms] = (scale, tuple(sorted(h for h in f if len(h) > 1)), len(sets[0]))
        r = seen[atoms]
        kind = "bridge" if isbridge else "star"
        cnt[typ + kind + str(len(r[1]) if r else "outside")] += 1
        if r and len(r[1]) >= 3:
            scale, lst, n = r
            samples.append(
                dict(
                    typ=typ,
                    idx=i,
                    parent=parent,
                    kind=kind,
                    scale=scale,
                    n=n,
                    H=lst,
                    cells=prod(map(len, lst)),
                    target=target,
                )
            )
        if i % 200 == 0:
            print(typ, i, len(samples), flush=True)
    print(cnt, flush=True)
    (out / "catalogs.json").write_text(json.dumps(samples, separators=(",", ":")))
    (out / "scope.json").write_text(json.dumps(cnt, indent=2))


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
