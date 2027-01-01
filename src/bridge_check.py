"""Check the bridge construction and the cover in Section 3. Standard Python."""

from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def test_lower(n):
    a = tuple(3 * n + i for i in range(1, n + 1))
    b = tuple(10 * n - i for i in range(1, n + 1))
    K = 2 * dot(a, b)
    s = K - sum(b)

    def options(values, flip):
        return {
            frozenset(S): tuple(
                sorted((v * (1 + (i in S)) for i, v in enumerate(values)), reverse=flip)
            )
            for S in combinations(range(n), n // 2)
        }

    left, right = options(a, False), options(b, True)
    assert len(set(left.values())) == len(set(right.values())) == comb(n, n // 2)
    success = 0
    for S, x in left.items():
        for T, y in right.items():
            assert max(x) < min(y)
            v = dot(x, y)
            if n <= 6:
                assert v == min(dot(x, w) for w in permutations(y))
            assert v >= K and (v == K) == S.isdisjoint(T)
            if v == K:
                success += 1
                assert sum(j * (j - 1) for j in x) <= s
    assert success == len(left)
    print("n, K, s, optimal pairs, tested pairs", n, K, s, success, len(left) ** 2)


def test_upper(n):
    # Each side has a single leaf with unit bridge degrees. Pool different
    # catalogs to test all cross pairs of the same size and threshold.
    X = list(combinations_with_replacement(range(1, 5), n))
    Y = [v[::-1] for v in X]
    checks = 0
    for K in range(n, 16 * n + 1):
        expected = set()
        rectangles = set()
        for x, y in product(X, Y):
            if dot(x, y) > K:
                continue
            expected.add((x, y))
            s = K - sum(y)  # budget relative to this orientation
            # For this single-leaf catalog orient toward the true root as well.
            l, r = (x, y) if sum(x) <= sum(y) else (y[::-1], x[::-1])
            slack = K - max(sum(x), sum(y))
            assert sum((a - 1) * b for a, b in zip(l, r)) <= slack
            assert sum((a - 1) ** 2 if a <= b else b * b for a, b in zip(l, r)) <= slack
            k = sum(a <= b for a, b in zip(x, y))
            pre, suf = x[:k], y[k:]
            c = dot(x[k:], suf)
            assert n - k <= s and c <= 2 * s
            assert sum((a - 1) ** 2 for a in pre) + sum(b * b for b in suf) <= s
            rectangles.add((k, pre, suf, c))
        actual = set()
        for k, pre, suf, c in rectangles:
            A = [x for x in X if x[:k] == pre and dot(x[k:], suf) == c]
            B = [y for y in Y if y[k:] == suf and dot(pre, y[:k]) <= K - c]
            actual.update(product(A, B))
        assert actual == expected
        checks += len(X) * len(Y)
    return checks


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    for n in range(2, 13, 2):
        test_lower(n)
    print("Pair and threshold tests for the cover:", sum(test_upper(n) for n in range(1, 5)))
