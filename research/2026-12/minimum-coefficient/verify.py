"""Checks for the minimum-coefficient tensor note (README.md in this folder).

Part 1 is exact (rational arithmetic and SymPy). Part 2 is a 60-digit
numerical replay of the Nguyen Xuan-Pham-Pham epsilon-unfair family; it is a
calibration only and plays no role in any proof.
"""

from fractions import Fraction
from itertools import product
from math import comb
import random

import sympy as sp
from mpmath import mp, mpf, cos, findroot, pi, sqrt


def mul(p, q):
    r = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                r[i + j] += a * b
    return r


def lacunary(p, e):
    r = [0] * ((len(p) - 1) * e + 1)
    for i, a in enumerate(p):
        r[i * e] = a
    return r


def tensor(p, M, N):
    r = [1]
    for j in range(N):
        r = mul(r, lacunary(p, M**j))
    return r


def mu(p):
    return min(a for a in p if a > 0)


def check_tensor_identities():
    boolean_pairs = [
        ([1, 1], [1, 0, 1]),
        ([1, 1, 1], [1, 0, 0, 1]),
        ([1, 0, 1], [1, 1, 0, 0, 1, 1]),
    ]
    rng = random.Random(20261221)
    test_polys = [
        [Fraction(1)] + [Fraction(rng.randint(0, 4), 4) for _ in range(rng.randint(1, 4))] + [Fraction(1)]
        for _ in range(12)
    ]
    count = 0
    for A, B in boolean_pairs:
        C = mul(A, B)
        assert set(C) <= {0, 1}
        M = len(C)
        for N in (1, 2, 3):
            AN, BN, CN = tensor(A, M, N), tensor(B, M, N), tensor(C, M, N)
            assert mul(AN, BN) == CN and set(CN) <= {0, 1}
            assert mu(AN) == 1 and sum(a * b for a, b in zip(AN, BN)) == 1
            count += 1
    for A in test_polys:
        if not any(0 < a < 1 for a in A):
            continue
        M = 2 * len(A)
        s = sum(1 for a in A if a)
        r = len(set(A) | {0})
        for N in (1, 2, 3):
            AN = tensor(A, M, N)
            S = sum(M**j for j in range(N))
            assert len(AN) - 1 == (len(A) - 1) * S
            assert mu(AN) == mu(A) ** N
            assert sum(1 for a in AN if a) == s**N
            assert len(set(AN)) <= comb(N + r - 1, r - 1)
            for e, a in enumerate(AN):
                digits = [(e // M**j) % M for j in range(N)]
                expected = 1
                for d in digits:
                    expected *= A[d] if d < len(A) else 0
                assert a == expected
            count += 1
    return count


def check_palindromic_overlap():
    t, b1, b2, b3 = sp.symbols("t b1 b2 b3")
    A = [1, t, t, 1]
    B = [1, b1, b2, b3]
    c3 = sum(A[i] * B[3 - i] for i in range(4))
    overlap = sum(A[i] * B[i] for i in range(4))
    assert sp.expand(overlap - c3) == 0


def npp_family(n):
    m = 6 * n + 3
    theta = findroot(lambda th: 2 * cos(m * th) + 2 * cos(th) + 1, pi / 3 + sqrt(3) / m**2)
    t = 1 - 2 * cos(theta)
    A = [mpf(1), t, t, mpf(1)]
    D = 2 * m + 3
    C = [0] * (D + 1)
    for e, f in product((0, m - 1, m, m + 1, 2 * m), (0, 3)):
        C[e + f] += 1
    assert set(C) <= {0, 1}
    B = []
    for k in range(D - 2):
        B.append(C[k] - sum(A[i] * B[k - i] for i in range(1, 4) if 0 <= k - i < len(B)))
    residual = max(
        abs(C[k] - sum(A[i] * B[k - i] for i in range(4) if 0 <= k - i < len(B)))
        for k in range(D + 1)
    )
    alpha = max(0, -min(A + B), max(A + B) - 1)
    overlap = sum(A[i] * B[i] for i in range(4))
    return m, D, t, B, residual, alpha, overlap


def check_npp():
    mp.dps = 60
    rows = []
    for n in (1, 2, 3, 5, 10, 20, 50, 100):
        m, D, t, B, residual, alpha, overlap = npp_family(n)
        assert residual < mpf(10) ** -50
        assert 0 < t and abs(t - mpf(3) / m**2) <= mpf(7) / m**4
        assert abs(B[1] + t) < mpf(10) ** -50
        assert t <= alpha <= (1 + mpf(24) / m) * t
        assert abs(overlap - 1) < mpf(10) ** -50
        rows.append((n, D, t, t * D**2, min(B) / t))
    for n, D, t, scaled, ratio in rows:
        print(f"n={n:3d}  D={D:4d}  t={mp.nstr(t, 8):>12}  t*D^2={mp.nstr(scaled, 8):>10}  min(B)/t={mp.nstr(ratio, 6)}")
    assert abs(rows[-1][3] - 12) < mpf("0.1")
    return len(rows)


if __name__ == "__main__":
    exact = check_tensor_identities()
    check_palindromic_overlap()
    numerical = check_npp()
    print(
        f"Minimum-coefficient checks passed: {exact} exact tensor cases, "
        f"palindromic overlap identity, {numerical} numerical epsilon-unfair cases."
    )
