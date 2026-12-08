"""Replay the reflection controls and the seeded rational identity tests."""

from fractions import Fraction as F
from random import Random


def convolution(a, b, modulus=None):
    result = [0] * (modulus or (len(a) + len(b) - 1))
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[(i + j) % len(result)] += x * y
    return result


def defects(a, d):
    def triple(p, q):
        return sum(a[i] * a[i + p] * a[i + p + q] for i in range(len(a) - p - q))

    for h in range(1, d + 1):
        yield sum(x * y * (x - y) for x, y in zip(a, a[h:]))
    for p in range(1, d):
        for q in range(1, d - p + 1):
            yield triple(p, q) - triple(q, p)


def check(a, b):
    c = convolution(a, b)
    u = convolution(a, b[::-1])
    assert sum(x * x for x in u) == sum(x * x for x in c)
    delta = sum(x**3 for x in u) - sum(x**3 for x in c)
    d = min(len(a), len(b)) - 1
    assert delta == 3 * sum(x * y for x, y in zip(defects(a, d), defects(b, d), strict=True))
    return max(c), max(u), delta


def main():
    rng = Random(12531)

    def sample():
        return [F(rng.randrange(5), rng.randrange(1, 6)) for _ in range(rng.randrange(2, 9))]

    for _ in range(250):
        check(sample(), sample())

    half = F(1, 2)
    assert check([1, half, 0, 1], [1, half, 0, 0, 0, 0, 0, 1]) == (1, F(5, 4), F(3, 16))
    a = [1 if i in (0, 20) else half if i in (1, 4, 7, 13) else 0 for i in range(21)]
    b = [int(i in (0, 3, 9)) for i in range(21)]
    assert set(convolution(a, b, 21)) == {0, 1}
    assert max(convolution(a, [b[-i] for i in range(21)], 21)) == F(3, 2)
    for alpha in (F(1, 7), F(1, 3), half, F(5, 7)):
        assert -alpha * (1 - alpha) < 0
    print(
        "PASS: 250 rational reflection identities, endpoint and cyclic controls, negative minors."
    )


if __name__ == "__main__":
    main()
