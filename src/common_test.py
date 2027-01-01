"""Recheck common powers of two and the estimate-driven capacity tests."""

from pathlib import Path
import csv

root = Path(__file__).resolve().parent.parent / "results"


def load(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


if not __debug__:
    raise SystemExit("Enable assertions")
R = load("identity.csv")
models = ["bayescard", "deepdb", "flat", "neurocard"]
for k, target in zip(
    ["mass1", "pair1", "priced1", "used1", "pair4", "pair16", "used4", "used16"],
    [81, 84, 95, 95, 115, 140, 125, 147],
):
    assert sum(int(r[k]) > int(r["K"]) for r in R) == target
for j in range(0, len(R), 4):
    rows = R[j : j + 4]
    assert [r["model"] for r in rows] == models
    for k in rows[0]:
        if k not in ["model", "K"]:
            assert len({r[k] for r in rows}) == 1
for name, records, want in [
    ("STATS-CEB", R[::4], [[5248, 4346, 4741, 4918, 5012], [255, 9, 15, 32, 64]]),
    (
        "JOB-light",
        load("job/results.csv"),
        [[1480, 1331, 1343, 1358, 1374], [70, 22, 23, 24, 25]],
    ),
]:
    fields = ["A", "anon", "used1", "used4", "used16"]
    counts = [[0] * len(fields) for _ in range(2)]
    for r in records:
        A = int(r["A"])
        K = []
        v = 1
        while v < A:
            K.append(v)
            v *= 2
        assert K
        for j in ["1", "4", "16"]:
            tag = "priced" if name == "STATS-CEB" else "price"
            assert int(r["used" + j]) == max(int(r["pair" + j]), int(r[tag + j])) <= A
        U = int(r["upper"] if name == "STATS-CEB" else r["up"])
        assert not any(int(r["anon"]) <= k < U for k in K)
        for i, f in enumerate(fields):
            counts[0][i] += sum(k < int(r[f]) for k in K)
            counts[1][i] += K[-1] < int(r[f])
    print(name, counts)
    assert counts == want
J = load("job/results.csv")
assert all(r["anon"] == r["up"] for r in J)
assert sum(int(r["pair"]) > int(r["B"]) + 6 for r in J) == 46
assert all(r["pair"] == r["anon"] or int(r["pair"]) > int(r["B"]) + 6 for r in J)
assert [int(J[59][k]) for k in ["query", "A", "anon", "used16"]] == [
    60,
    9537310863,
    12022477,
    358559411,
]
print("All threshold comparisons passed.")
