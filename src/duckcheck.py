"""Independent regrouping from raw CSV via DuckDB. No query file is executed."""

from pathlib import Path
from math import prod
from collections import Counter
import json
import sys
import csv
import duckdb
import re
from stats import queries


def regroup(db, atoms):
    fs = []
    use = {}
    ws = []
    fields = []
    br = None
    for i, (table, filt, cols) in enumerate(atoms):
        assert re.fullmatch("[a-zA-Z]+", table)
        where = []
        for col, op, x in filt:
            assert op in (">=", "<=", "=") and re.fullmatch("[A-Za-z0-9_]+", col)
            if re.fullmatch("-?[0-9]+", x):
                v = x
            else:
                assert re.fullmatch("[0-9 :.-]+", x)
                v = "TIMESTAMP '" + x + "'"
            where.append('"' + col + '"' + op + v)
        keys = []
        for j, col in cols:
            assert re.fullmatch("[A-Za-z0-9_]+", col)
            keys.append('"' + col + '" AS k' + str(j))
            use.setdefault(j, []).append(i)
        if len(cols) == 2:
            br = i
        fs.append(
            "(SELECT "
            + ", ".join(keys)
            + f", count(*) AS w{i} FROM {table}"
            + (" WHERE " + " AND ".join(where) if where else "")
            + f" GROUP BY ALL) AS t{i}"
        )
        ws.append("w" + str(i))
    if br is not None:
        fs.insert(0, fs.pop(br))
    l = len(use)
    fields = ["k" + str(j) for j in range(l)]
    # Natural joins only identify the generated key names.
    rows = db.execute(
        "SELECT " + ",".join(fields + ws) + " FROM " + " NATURAL JOIN ".join(fs)
    ).fetchall()
    actual = sum(prod(r[l:]) for r in rows)
    sides = []
    scale = 1
    for j in range(l):
        deg = Counter()
        if br is not None:
            for r in rows:
                deg[r[j]] += r[l + br]
        vary = []
        for i in use[j]:
            if i == br:
                continue
            v = list({r[j]: r[l + i] for r in rows}.values())
            if min(v) == max(v):
                scale *= v[0]
            else:
                vary.append(v)
        sides.append((list(deg.values()), vary))
    if l == 1:
        final = sides[0][1]
    else:
        options = []
        for (d, X), (e, Y) in (sides, sides[::-1]):
            if not X:
                if min(e) == max(e):
                    options.append((scale * e[0], Y))
                else:
                    options.append((scale, [e] + Y))
            elif len(X) == 1 and max(e) == 1:
                options.append(
                    (
                        scale,
                        [
                            [
                                v
                                for v, k in zip(sorted(X[0]), sorted(d, reverse=True))
                                for _ in range(k)
                            ]
                        ]
                        + Y,
                    )
                )
        assert options
        scale, final = options[0]
    return (
        actual,
        scale,
        sorted([list(pair) for pair in sorted(Counter(arr).items())] for arr in final),
    )


def run(src, out):
    db = duckdb.connect()
    db.execute("SET threads=2")
    for p in src.glob("*.csv"):
        assert re.fullmatch("[a-zA-Z]+", p.stem)
        db.execute(
            "CREATE TABLE " + p.stem + " AS SELECT * FROM read_csv_auto(?, sample_size=-1)",
            [str(p)],
        )
    chosen = {(a["typ"], a["idx"]): a for a in json.loads((out / "catalogs.json").read_text())}
    seen = {}
    with (out / "actual.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["typ", "idx", "actual"])
        for t, i, k, target, atoms in queries(src):
            if (t, i) not in chosen:
                continue
            if atoms not in seen:
                seen[atoms] = regroup(db, atoms)
            actual, scale, H = seen[atoms]
            a = chosen.pop((t, i))
            assert target in (actual, None), (t, i, target, actual)
            assert (scale, H) == (a["scale"], a["H"]), (t, i, scale, a["scale"])
            w.writerow([t, i, actual])
            if len(chosen) % 100 == 0:
                print(len(chosen), len(seen), flush=True)
    assert not chosen
    print("Distinct relational expressions", len(seen))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. These checks need assertions.")
    run(Path(sys.argv[1]), Path(sys.argv[2]))
