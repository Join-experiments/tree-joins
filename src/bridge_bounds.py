"""Elementary lower and upper bounds for a two-key bridge."""

from itertools import combinations, product
from math import prod
import numpy as np


def side(columns, degree):
    a = [np.asarray(col, dtype="int64") for col in columns]
    D = np.asarray(degree[::-1], dtype="int64")
    factors = [np.repeat(x, D) for x in a]
    streams = []
    for sign in (1, -1):
        v = a[0].copy()
        for x in a[1:]:
            v = np.sort(v[::sign] * x)
        streams.append(np.repeat(v, D))
    return factors, streams


def compute(sides):
    m = sum(sides[0][0])
    X, Y = [side(fs, d) for d, fs in sides]
    vals = X[0] + Y[0]
    mins = [int(v[0]) for v in vals]
    M = prod(mins)
    bound = m * M + sum((M // a) * int((v - a).sum()) for a, v in zip(mins, vals))
    for (i, a), (j, b) in combinations(enumerate(mins), 2):
        bound += int((vals[i] - a) @ (vals[j][::-1] - b)) * (M // a // b)
    upper = min(int(a @ b[::-1]) for a, b in product(X[1], Y[1]))
    b = max([m] + [sum(f) for d, fs in sides for f in fs])
    return b, max(b, bound), upper
