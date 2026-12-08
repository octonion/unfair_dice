#!/usr/bin/env python3
"""Exact checks for the fixed-size arithmetic encoding research note.

These verify algebraic identities, not the unrestricted unfair-dice conjecture.
Requires SymPy. Run with Python 3.
"""

from itertools import product
import json
import sympy as sp


x, u = sp.symbols("x u")
minimal = u**2 + u - 1


def reduce_u(expr):
    return sp.rem(sp.expand(expr), minimal, u)


def fibonacci_checks(limit=80):
    fib = [0, 1]
    for _ in range(limit + 1):
        fib.append(fib[-1] + fib[-2])
    powers = [sp.Integer(1)]
    for _ in range(2 * limit + 1):
        powers.append(reduce_u(powers[-1] * u))
    for n in range(1, limit + 1):
        assert reduce_u(fib[n + 1] * powers[n] + fib[n] * powers[n + 1] - 1) == 0
        eps_num = (-1)**n * powers[2 * n + 1]
        assert reduce_u((2 * u + 1) * fib[n + 1] * powers[n] - (1 + u) - eps_num) == 0
        assert reduce_u((2 * u + 1) * fib[n] * powers[n + 1] - u + eps_num) == 0
        p = sp.Poly(powers[n], u)
        a, b = p.nth(0), p.nth(1)
        assert a*a - a*b - b*b == (-1)**n
    norms = {}
    for n in (3, 4, 5):
        v = 1 - powers[n]
        norm = reduce_u(v * v.subs(u, -1-u))
        norms[str(n)] = int(norm)
    assert norms == {"3": 4, "4": -5, "5": 11}
    return {"tensor_depths_checked": limit, "norms_of_1_minus_u_power": norms}


def template_polynomial(M, kappa):
    k = M.rows
    T = x * sp.eye(k) + M
    D = (-M).charpoly(x).as_expr() if k else sp.Integer(1)
    if k:
        N = T.adjugate() * sp.ones(k, 1)
        correction = (sp.Matrix(1, k, kappa) * N)[0]
    else:
        correction = sp.Integer(0)
    F = sp.expand((x*x-x+1)*D-correction)
    H = sp.zeros(k + 2)
    H[0, 0], H[0, 1], H[1, 0] = -1, 1, -1
    for i in range(k):
        H[0, i + 2] = kappa[i]
        H[i + 2, 1] = 1
        for j in range(k):
            H[i + 2, j + 2] = M[i, j]
    characteristic = (-H).charpoly(x).as_expr()
    assert sp.expand(F - characteristic) == 0
    assert sp.Poly(F, x).LC() == 1
    assert sp.degree(F, x) == k + 2
    assert max(sum(abs(H[i, j]) for j in range(k + 2)) for i in range(k + 2)) <= k + 2
    if k >= 1:
        complement = sp.eye(k + 2) + H
        assert max(sum(abs(complement[i, j]) for j in range(k + 2)) for i in range(k + 2)) <= k + 1
    return F


def determinant_checks(max_k=3):
    count = 0
    by_k = {}
    for k in range(max_k + 1):
        entries = [(i, j) for i in range(k) for j in range(k) if i != j]
        subtotal = 0
        for bits in product((0, 1), repeat=len(entries)):
            M = sp.zeros(k)
            for (i, j), value in zip(entries, bits):
                M[i, j] = value
            for kappa in product((0, 1), repeat=k):
                template_polynomial(M, kappa)
                count += 1
                subtotal += 1
        by_k[str(k)] = subtotal
    assert count == 531
    # An explicit positive false positive for the necessary template.
    M = sp.ones(3) - sp.eye(3)
    F = template_polynomial(M, (1, 1, 0))
    assert sp.expand(F - x*(x-1)**2*(x*x+x-1)) == 0
    d = sp.ones(3, 1) * (1-u)
    residual = (u*sp.eye(3)+M)*d - sp.ones(3, 1)
    assert all(reduce_u(v) == 0 for v in residual)
    assert reduce_u(d[0]+d[1]-(1-u+u*u)) == 0
    # Five opposite fractional weights would all equal u^2. No subset sums to 1.
    assert all(reduce_u(j*(1-u)-1) != 0 for j in range(6))
    # A singular instance: 10-cycle adjacency has eigenvalue -u.
    # The adjugate argument remains valid and the same positive weights solve the template.
    M10 = sp.zeros(10)
    for i in range(10):
        M10[i, (i-1) % 10] = 1
        M10[i, (i+1) % 10] = 1
    D10 = (-M10).charpoly(x).as_expr()
    assert reduce_u(D10.subs(x, u)) == 0
    d10 = sp.ones(10, 1) * (1-u)
    assert all(reduce_u(v) == 0 for v in (u*sp.eye(10)+M10)*d10-sp.ones(10, 1))
    return {
        "all_templates_checked": count,
        "templates_by_interior_count": by_k,
        "false_positive_annihilator": str(sp.factor(F)),
        "singular_positive_template_checked": "10-cycle, a=u, d_i=u^2",
    }


def main():
    result = {
        "status": "all exact checks passed",
        "scope": "Algebraic identities and illustrative necessary templates only; no proof of the general conjecture.",
        "fibonacci": fibonacci_checks(),
        "determinants": determinant_checks(),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
