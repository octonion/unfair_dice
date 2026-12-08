"""Independent exact algebra for the four-term Fourier bound and strip estimates."""

from itertools import product
from math import comb

from sympy import Poly, Rational as Q, cancel, diff, expand, symbols


def require(condition, label):
    if not condition:
        raise ArithmeticError(label)


def moments():
    b, x, t, j = symbols("b x t j")
    h = b**2
    ell = j + Q(1, 2)
    # Euler differentiation generates sum_{j>=0} j^i t^j.
    powers = [1 / (1 - t)]
    for _ in range(3):
        powers.append(cancel(t * diff(powers[-1], t)))

    target = (h + x) * (h - x) ** 2 / 2
    for ratio, scale, log_derivative in (
        (x / h, h, 4 * b / (h - x) - (j + 1) / b),
        (h / x, x, 4 * b / (h - x) + j / b),
    ):
        for weight, expected in (
            (ell, target),
            (ell * (ell**2 - Q(1, 4)), 3 * h * x * (h + x)),
            (ell * log_derivative**2, 3 * (3 * h**2 + x**2) / 2),
        ):
            poly = Poly(weight, j)
            total = sum(poly.nth(i) * powers[i] for i in range(poly.degree() + 1))
            exact = (h - x) ** 4 * total.subs(t, ratio) / scale
            require(cancel(exact - expected) == 0, "geometric moment")
    # The inner branch formula for the derivative extends to b=0 by
    # cancellation. Only j=1 has nonzero derivative there.
    require(cancel(Q(3, 2) * (x**2 / x) ** 2 - 3 * x**2 / 2) == 0, "b=0")

    u, w = 3 - b, 4 - (b - 1) ** 2
    energy = (
        u**2 * (Q(17, 4) * target + 3 * h * x * (h + x) + 3 * w * (3 * h**2 + x**2) / 2)
        - u * (b - 1) * target
    )
    z = symbols("z")
    average = expand(energy.subs(b, 1 + z + 1 / z)).coeff(z, 0)
    require(expand(4 * average) == 55 * x**3 + 74 * x**2 + 33 * x + 285, "angular average")
    roots = [2, Q(12, 5), Q(19, 6)]
    first = 0
    for k, lower in enumerate(roots):
        l_k = k + Q(1, 2)
        require(l_k**2 + Q(47, 12) >= lower**2, "lattice sum")
        first += 1 / (l_k * lower)
    bound = Q(44, 7) * (first + Q(1, 3)) * average.subs(x, 1)
    require(bound == Q(4869469, 3990) < 35**2, "Wiener constant")


def nonnegative(p, r):
    # Bernstein coefficients of p(1+2t) on [0,1].
    poly = Poly(p.subs(r, 1 + 2 * r), r)
    n = poly.degree()
    return all(
        sum(poly.nth(i) * Q(comb(j, i), comb(n, i)) for i in range(j + 1)) >= 0
        for j in range(n + 1)
    )


def boundaries():
    r, y = symbols("r y")
    G = 1 + y + y**2
    filt = Poly((1 - y) ** 2 * (G**2 - r**2 * y**2) ** 2, y)
    for row, allowance in [
        (1, 8 * r**3),
        (2, 8 * r**3),
        (4, 2 * r**3),
        (5, 2 * r**3),
        (6, 2 + 0 * r),
        (7, 1 + 0 * r),
        (8, 0 * r),
    ]:
        # The final column has a binary word below the old bottom. Offsets
        # one and two vanish, and occupied offsets differ by at least three.
        for word in product((0, 1), repeat=10 - row - 2):
            if any(sum(word[j : j + 3]) > 1 for j in range(len(word))):
                continue
            value = sum(bit * filt.nth(row + j + 3) for j, bit in enumerate(word))
            for sign in (-1, 1):
                p = allowance + sign * value
                require(p == 0 or nonnegative(p, r), (row, word, sign))

    # Verify the bounds used for drops >=5 independently of the interval lists.
    for k in range(7, 12):
        inverse = [1]
        denominator = Poly(G**k, y)
        for i in range(1, 6):
            inverse.append(-sum(denominator.nth(j) * inverse[i - j] for j in range(1, i + 1)))
        H = [expand(sum(filt.nth(j) * inverse[i - j] for j in range(i + 1))) for i in range(6)]
        h, B, C = k - 2, -H[4], H[5]
        require(h * 2 ** (k - 3) > 43, "radius reduction")
        require(H[2].subs(r, 2) > 0 and H[2] == comb(k - 2, 2) - 2 * r**2, "second row")
        for p in (B - h + 1 - 37, C - H[2] - h - 37):
            require(nonnegative(p.subs(r, (1 + r) / 2), r), "deep drop")
    require(comb(10, 2) - 2 == 43 and comb(10, 2) - 2 * 9 - 2 > 0, "width tail")


if __name__ == "__main__":
    moments()
    boundaries()
    print("Exact Fourier moments, angular average, boundary words and width bounds passed.")
