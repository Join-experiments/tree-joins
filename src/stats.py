"""Read the two original STATS-CEB SQL files; fixed parser never executes their contents."""

from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import re
import sys
import csv
import numpy as np


def queries(folder):
    for name in ("full", "sub"):
        for i, line in enumerate((folder / (name + ".sql")).read_text().splitlines()):
            lhs, rhs = line.split("||")
            key, sql, target = (i, rhs, int(lhs)) if name == "full" else (int(rhs), lhs, None)
            fr, where = sql.strip().rstrip("; ").split(" WHERE ")
            aliases = {a: t for t, a in re.findall(r"(\w+) as (\w+)", fr)}
            assert len(aliases) == len(set(aliases.values()))
            f = defaultdict(list)
            eq = []
            for c in where.split(" AND "):
                m = re.fullmatch(r"(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)", c.strip())
                if m:
                    a, x, b, y = m.groups()
                    pair = {(a, x), (b, y)}
                    for e in eq.copy():
                        if not pair.isdisjoint(e):
                            pair.update(e)
                            eq.remove(e)
                    eq.append(pair)
                else:
                    a, col, op, val = re.fullmatch(
                        r"(\w+)\.(\w+)\s*(>=|<=|=)\s*(.+)", c.strip()
                    ).groups()
                    val = val.replace("::timestamp", "").strip("'")
                    f[a].append((col, op, val))
            eq = sorted(eq, key=lambda e: tuple(sorted(e)))
            assert len(eq) in (1, 2) and all(len({a for a, x in e}) == len(e) for e in eq)
            atoms = [
                (
                    aliases[a],
                    tuple(sorted(f[a])),
                    tuple((i, x) for i, e in enumerate(eq) for u, x in e if u == a),
                )
                for a in aliases
            ]
            assert all(len(C) > 0 for _, _, C in atoms)
            assert sum(len(C) - 1 for _, _, C in atoms) == len(eq) - 1
            yield name, i, key, target, tuple(sorted(atoms))


def loader(folder):
    @lru_cache(None)
    def table(name):
        with (folder / (name + ".csv")).open(encoding="utf8", newline="") as fp:
            rd = csv.reader(fp)
            cols = next(rd)
            data = {k: [] for k in cols}
            for row in rd:
                for col, val in zip(cols, row):
                    data[col].append(
                        val if "Date" in col else (int(val) if val else -999999999)
                    )
        return {
            k: np.asarray(d, dtype="S32" if "Date" in k else "int64") for k, d in data.items()
        }

    @lru_cache(96)
    def column(name, flt, keys):
        a = table(name)
        mask = np.ones(len(a["Id"]), dtype=bool)
        for x in keys:
            mask &= a[x] != -999999999
        for col, op, v in flt:
            arr = a[col]
            date = "Date" in col
            v = v.encode() if date else int(v)
            mask &= arr != (b"" if date else -999999999)
            mask &= {"=": np.equal, ">=": np.greater_equal, "<=": np.less_equal}[op](arr, v)
        return tuple(a[x][mask] for x in keys)

    @lru_cache(130)
    def freq(name, flt, x):
        (a,) = column(name, flt, (x,))
        return dict(zip(*(p.tolist() for p in np.unique(a, return_counts=True))))

    def get(atoms):
        bridge = None
        groups = defaultdict(list)
        for n, f, C in atoms:
            if len(C) == 2:
                bridge = column(n, f, tuple(x for _, x in C))
            else:
                ((k, x),) = C
                groups[k].append(freq(n, f, x))
        return bridge, tuple(groups[k] for k in range(len(groups)))

    return get


def reduce_join(bridge, groups):
    live = [set.intersection(*(set(m) for m in g)) for g in groups]
    if bridge is None:
        return None, live
    x, y = bridge
    mask = np.isin(x, list(live[0])) & np.isin(y, list(live[1]))
    return (x[mask], y[mask]), [set(x[mask].tolist()), set(y[mask].tolist())]


if __name__ == "__main__":
    data = Path(sys.argv[1])
    print(
        Counter(
            (name, max(len(c) for _, _, c in atoms), len(atoms))
            for name, _, _, _, atoms in queries(data)
        )
    )


def signature(atoms, keep):
    keys = defaultdict(set)
    sel = set()
    for t, f, C in atoms:
        if t in keep:
            sel.add((t, f))
            for i, x in C:
                keys[i].add((t, x))
    return frozenset(sel), frozenset(frozenset(a) for a in keys.values() if len(a) > 1)
