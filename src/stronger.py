"""Continuous relaxation using mandatory order statistics of row products."""

import math
from collections import Counter
from verify_workload import arrays
from math import prod


def water(H):
    V = arrays(H)
    n = len(V[0])
    m = prod(v[0] for v in V)
    floor = [max(x * (m // v[0]) for x, v in zip(row, V)) for row in zip(*V)]
    logG = sum(c * math.log(v) for h in H for v, c in h)
    cap = sum(floor)
    D = 1
    tail = 0
    G = prod(v**c for h in H for v, c in h)
    for w, k in sorted(Counter(floor).items(), reverse=True):
        if logG / n >= math.log(w) + 1e-9:
            break
        if logG / n > math.log(w) - 1e-9 and G >= D * w**n:
            break
        D *= w**k
        logG -= k * math.log(w)
        tail += k * w
        n -= k
    if not n:
        assert D == G
        return cap
    assert G >= D * floor[n - 1] ** n
    if n < len(floor):
        assert G <= D * floor[n] ** n
    z = math.ceil(n * math.exp(logG / n))
    v = n**n * G
    while D * z**n < v:
        z += 1
    while D * (z - 1) ** n >= v:
        z -= 1
    return tail + z
