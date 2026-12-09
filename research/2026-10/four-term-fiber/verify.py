"""Exact checks for the directional, reciprocal and spectral identities."""
from fractions import Fraction as F
from itertools import product
from math import factorial, prod


def weight(point):
    return factorial(sum(point)) // prod(map(factorial, point))


def check_directions():
    count = 0
    for center in product(range(6), repeat=3):
        for step in product(range(-2, 3), repeat=3):
            if not min(step) < 0 < max(step):
                continue
            low = tuple(x - dx for x, dx in zip(center, step))
            high = tuple(x + dx for x, dx in zip(center, step))
            if min(low + high) < 0:
                continue
            assert weight(center)**2 > weight(low) * weight(high)
            count += 1
    return count


def multiply(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    return out


def check_two_gaps():
    count = 0
    factors = [(1, *middle, 1) for length in range(6)
               for middle in product((0, 1), repeat=length)]
    for a, b in product(factors, repeat=2):
        original = multiply(a, b)
        if max(original) > 1 or original.count(0) != 2:
            continue
        twin = multiply(a, b[::-1])
        assert sum((v-1)**2 for v in twin) == 2
        if twin.count(0) == 2:
            assert set(twin) == {0, 1}
        count += 1
    assert count
    return count


def check_residues():
    roots = (-3, -4, -5)
    denominator = [F(1)]
    for root in roots:
        denominator = multiply(denominator, [1, F(-1, root)])
    assert sum(denominator) == 2
    coefficients = [F(1)]
    for n in range(24):
        if n:
            coefficients.append(-sum(denominator[j] * coefficients[n-j]
                                    for j in range(1, min(n, 3) + 1)))
        value = 0
        for root in roots:
            derivative = sum(j * c * root**(j-1) for j, c in enumerate(denominator) if j)
            value -= F(1, root**(n+1)) / derivative
        assert value == coefficients[n]


if __name__ == "__main__":
    print(f"{check_directions()} strict directional inequalities")
    print(f"{check_two_gaps()} two-gap products")
    check_residues()
    print("24 exact Taylor coefficients agree with the corrected pole sum")
