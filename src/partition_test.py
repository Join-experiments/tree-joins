"""Compare the tree and prefix bounds for all seven budgets in Table 3."""

import json
import sys
import csv
from collections import Counter
from functools import lru_cache
from pathlib import Path
import additive
from stars import residual, hist
from streams import dot, decode

base = Path(__file__).resolve().parent.parent / "results"


@lru_cache(None)
def optimum(weight, leaves, t):
    n = len(weight)
    cols = (weight,) + tuple(f[:n] for f in leaves)
    z = n + sum(sum(f) - n for f in cols)
    q = max(0, sum(sum(x > 1 for x in f) for f in cols) - n)
    if q > t:
        return None
    # The leading 1 is the expansion point even when its multiplicity is zero.
    C = tuple((((1, 0),) + h if h[0][0] != 1 else h) for h in map(hist, cols))
    return z + residual(C, q, 1)


def side(r, k, t):
    m, G = r["rs"][0]
    d = decode(G[k])[::-1]
    F = tuple(decode(C[k]) for n, C in r["rs"][1:] if k in C)
    value = optimum(d, F, t)
    if value is None or value > m + sum(sum(f) - len(f) for f in F) + t:
        return None
    prefixes = [0]
    for i, a in enumerate(d):
        for last in range(1, a + 1):
            v = optimum(d[:i] + (last,), F, t)
            assert v is not None
            prefixes.append(v)
    assert value == prefixes[-1]
    envelope = sorted(y - x for x, y in zip(prefixes, prefixes[1:]))
    one = [[x - 1 for x, rpt in zip(f, d) for _ in range(rpt)] for f in F]
    return value, envelope, one


def compare(r, t):
    m = r["rs"][0][0]
    K = r["B"] + t
    A = side(r, "0", t)
    B = side(r, "1", t)
    if A is None or B is None:
        return K + 1, None
    x, y = dot(A[1], B[1]), A[0] + B[0] - m + sum(dot(a, b) for a in A[2] for b in B[2])
    return x, y


def main(folder):
    source = json.loads((folder / "census.json").read_text())
    print(source["counts"])
    C = source["cases"]
    results = []
    t = 6
    for i, r in enumerate(C):
        K = r["B"] + t
        assert r["lo"] <= K and r["lo"] < r["up"]
        B, A = additive.near(r["ds"], r["rs"], t)
        assert B == r["B"] and min(A, default=K + 1) >= r["lo"]
        x, y = compare(r, t)
        assert max(x, y or 0) <= min(A, default=r["up"])
        state = (
            "upper fits"
            if r["up"] <= K
            else "side cap"
            if y is None
            else "prefix or side"
            if max(x, y) > K
            else "fit"
            if A
            else "excluded"
        )
        row = {k: r[k] for k in ("query", "axis", "width", "bucket", "b", "B", "lo", "up")}
        row.update(
            prefix=x if y is not None else "",
            side=y,
            K=K,
            totals=" ".join(map(str, A)),
            status=state,
        )
        results.append(row)
        if i % 100 == 0:
            print("processed", i, flush=True)
    if folder.resolve() != base.resolve():
        with (folder / "partition_results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    out = base / "partition_results.csv"
    with out.open(newline="") as f:
        assert list(csv.DictReader(f)) == [
            {k: "" if v is None else str(v) for k, v in r.items()} for r in results
        ], "Partition results differ from Table 3"
    for label in (
        "upper fits",
        "side cap",
        "prefix or side",
        "fit",
        "excluded",
        "all no",
        "all yes",
        "all",
    ):
        ids = [
            i
            for i, r in enumerate(results)
            if r["status"] == label
            or label == "all"
            or (label == "all no" and not r["totals"])
            or (label == "all yes" and r["totals"])
        ]
        print(
            label,
            len(ids),
            "catalogs",
            len(set(str(C[i]["rs"]) for i in ids)),
            "queries",
            Counter(C[i]["query"] for i in ids),
            "range s",
            min([C[i]["B"] - C[i]["b"] + t for i in ids], default=0),
            max([C[i]["B"] - C[i]["b"] + t for i in ids], default=0),
        )
    for t in range(7):
        open_ids = []
        no = []
        initial = []
        for i, r in enumerate(results):
            K = r["B"] + t
            if not r["lo"] <= K < r["up"]:
                continue
            initial.append(i)
            if r["side"] is None or max(r["side"], r["prefix"]) > K:
                continue
            open_ids.append(i)
            if not r["totals"] or min(map(int, r["totals"].split())) > K:
                no.append(i)
        print(
            t,
            len(initial),
            len(open_ids),
            len(no),
            len(set(str(C[i]["rs"]) for i in no)),
            Counter(C[i]["query"] for i in no),
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else base)
