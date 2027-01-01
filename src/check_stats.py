"""Recompute Table 4 from the final assignments and integer price certificates."""

import csv
import shutil
from collections import Counter
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import verify_workload

ROOT = Path(__file__).resolve().parent.parent
STATS = ROOT / "results" / "stats"


def crosses(lo, hi):
    """Does [lo, hi) contain a power of two?"""
    return (1 << (lo - 1).bit_length()) < hi


def main():
    # The search can return different solutions. Verify the published assignments directly.
    with TemporaryDirectory() as directory:
        work = Path(directory)
        for name in ("catalogs.json", "actual.csv", "price_final.jsonl"):
            shutil.copyfile(STATS / name, work / name)
        verify_workload.run(work, ROOT / "data")
        for name in ("verified.csv", "summary.json"):
            assert (work / name).read_text() == (STATS / name).read_text(), name

    with (STATS / "verified.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == len({(r["typ"], r["idx"]) for r in rows}) == 690
    gains = Counter()
    for row in rows:
        baseline, lo, hi = (int(row[k]) for k in ("baseline", "lb", "ub"))
        assert 0 < baseline <= lo <= hi
        assert (hi - lo) * 10000 < 48 * lo
        assert not crosses(lo, hi)
        gains[row["typ"]] += crosses(baseline, lo)
    assert gains == {"full": 4, "sub": 28}
    subplans = [r for r in rows if r["typ"] == "sub"]
    assert len(subplans) == 611
    for model in ("bayescard", "flat", "deepdb", "neurocard"):
        estimates = (ROOT / "data" / (model + ".txt")).read_text().splitlines()
        for row in subplans:
            assert not int(row["lb"]) <= Decimal(estimates[int(row["idx"])]) < int(row["ub"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    main()
