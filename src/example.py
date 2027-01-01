"""Enumerate leaf and bridge assignments for the example in Figure 1."""

from itertools import permutations, product
import sys
from pathlib import Path
from math import prod


def streams(*lists):
    # Fix the bridge degrees at 1, 1, 2. Vary every leaf independently.
    return {
        tuple(sorted(v + [v[-1]]))
        for columns in product(*(set(permutations(col)) for col in lists))
        for v in [[prod(row) for row in zip(*columns)]]
    }


def prefix_minima(options):
    return [min(sum(row[:j]) for row in options) for j in range(5)]


def check_example(a):
    x = streams((1, a, a), (1, 1, a + 1))
    y = streams((1, a + 1, 3 * a))
    # All bridge pairings, independently of the opposite sorting argument.
    exact = min(
        sum(i * j for i, j in zip(u, w)) for u, v in product(x, y) for w in permutations(v)
    )
    assert exact == a * a + 6 * a + 1
    p, q = prefix_minima(x), prefix_minima(y)
    assert p == [0, 1, 2, a + 2, 4 * a + 1]
    px, py = ([b - c for b, c in zip(m[1:], m)] for m in (p, q))
    assert sum(i * j for i, j in zip(px, reversed(py))) == 8 * a


def replay(folder):
    import duckdb

    sql = Path(__file__).resolve().parent.parent / "data/example.sql"
    with duckdb.connect() as db:
        for path in folder.glob("*.csv"):
            assert path.stem.isalpha()
            db.execute(
                f"CREATE TABLE {path.stem} AS SELECT * FROM read_csv_auto(?, sample_size=-1)",
                [str(path)],
            )
        rows = db.execute(sql.read_text()).fetchall()
        assert len(rows) == 24
        print("Query 64, PostId bucket 42:", len(rows), "rows")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    for a in [*range(2, 101), 1000]:
        check_example(a)
    print("Figure 1: checked 100 parameter values.")
    if len(sys.argv) > 1:
        replay(Path(sys.argv[1]))
