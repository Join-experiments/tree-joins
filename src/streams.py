def decode(H):
    return tuple(v for v, k in H for i in range(k))


def dot(x, y):
    return sum(a * b for a, b in zip(x, reversed(y)))
