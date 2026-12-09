"""Check the October twin identities and the two algebraic obstruction examples."""

from itertools import product

import sympy as sp


def check_examples():
    t, x = sp.symbols("t x")
    a = 1 + t * x + x**3
    b = 1 + (1 - t) * x + x**5
    coefficients = sp.Poly(a * b, x)
    assert coefficients.nth(3) == coefficients.nth(5) == 1
    assert sp.expand(coefficients.nth(2) - t * (1 - t)) == 0

    minimal = sp.Poly(t**3 + 2 * t**2 + t - 1, t)
    assert minimal.is_irreducible and minimal.discriminant() < 0
    assert minimal.count_roots(0, sp.Rational(1, 2)) == 1
    q = [1, t, t**2, 2 - t - t**2, 1]
    assert sp.expand(sum(q)) == 4
    assert sp.expand(sum(v**2 for v in q) - 4 - 2 * (t - 1) * minimal.as_expr()) == 0


def convolve(left, right):
    result = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i + j] += a * b
    return result


def check_twins():
    checked = boolean = 0
    for m in range(1, 6):
        for n in range(m + 1, 8):
            for middle in product((0, 1), repeat=m + n - 2):
                a = (1, *middle[:m-1], 1)
                b = (1, *middle[m-1:], 1)
                c = convolve(a, b)
                q = convolve(a, b[::-1])
                assert convolve(q, q[::-1]) == convolve(c, c[::-1])
                assert sum(q) == sum(c)
                s = [i for i, v in enumerate(a) if v]
                t = [i for i, v in enumerate(b) if v]
                assert {i + j for i in s for j in t} == {k for k, v in enumerate(c) if v}
                assert {n + i - j for i in s for j in t} == {k for k, v in enumerate(q) if v}
                checked += 1
                if max(c) == 1:
                    assert sum(v*v for v in q) == sum(c)
                    assert max(q) == 1
                    boolean += 1
    return checked, boolean


if __name__ == "__main__":
    check_examples()
    pairs, boolean_products = check_twins()
    print(f"Both symbolic examples passed. Checked {pairs} pairs and {boolean_products} Boolean products.")
