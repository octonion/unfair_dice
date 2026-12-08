#!/usr/bin/env python3
"""Exact algebra checks for the two-paper unfair-dice addendum.

Requires Python 3 and SymPy. These checks audit the displayed identities
and finite cardinality reductions. The mathematical proofs are in
two_papers.md.
"""

from itertools import product
from collections import Counter
import sympy as sp


def check_cauchy_discrepancy():
    ell, f, v, g = sp.symbols("ell f v g", nonzero=True)
    u = f*v/g + ell*f
    norm_n_squared = f*v + ell**2*f*g
    norm_m_squared = f*g
    norm_t_squared = u*v + ell**2*f*v + ell**4*f*g
    discrepancy = norm_n_squared**2 - norm_m_squared*norm_t_squared
    assert sp.factor(discrepancy) == ell*(ell-1)*f**2*v*g


def check_golden_trace_and_norm():
    u, v = sp.symbols("u v", real=True)
    # a^2+a=1, Tr(a)=-1, Norm(a)=-1, q=u+v*a.
    trace_q_squared = 2*u*u-2*u*v+3*v*v
    norm_q = u*u-u*v-v*v
    assert sp.expand(trace_q_squared**2-4*norm_q**2
                     -5*v*v*(2*u-v)**2) == 0


def check_difference_triple():
    a, c = sp.symbols("a c", nonzero=True)
    xs = [1, a, c]
    ys = [(a+c-1)/(2*a*c), (1+c-a)/(2*c), (1+a-c)/(2*a)]
    for i in range(3):
        for j in range(i+1, 3):
            assert sp.simplify(xs[i]*ys[j]+xs[j]*ys[i]-1) == 0

    b = 1-a
    c_wrong = b+2*a*a
    assert sp.expand(c_wrong*(1-2*a)-a
                     -(1-4*a*(1-a+a*a))) == 0
    E = a*a+b*b
    c_right = b/E
    assert sp.simplify(ys[0].subs(c, c_right)-b) == 0
    assert sp.simplify(ys[1].subs(c, c_right)-(1-a*b)) == 0
    assert sp.simplify(ys[2].subs(c, c_right)-(1-c_right*b)) == 0
    assert sp.expand(1-c*b-a-b*(1-c)) == 0


def check_nonmonic_cubic_obstruction():
    a = sp.symbols("a")
    b, E = 1-a, a*a+(1-a)**2
    F = 2*a**3-4*a*a+5*a-2
    assert sp.expand(E*(1-a*b)-b-a*F) == 0
    assert [int(F.subs(a, k)) % 3 for k in range(3)] == [1, 1, 2]
    assert sp.Poly(F, a).is_irreducible
    assert sp.Poly(F, a).primitive()[0] == 1
    monic = sp.Poly(F, a).monic()
    assert monic.all_coeffs() == [1, -2, sp.Rational(5, 2), -1]
    assert monic.get_domain() == sp.QQ


def compositions(n, k):
    if k == 1:
        if n >= 1:
            yield (n,)
        return
    for first in range(1, n-k+2):
        for rest in compositions(n-first, k-1):
            yield (first,)+rest


def check_small_class_counts():
    # Each side has >=3 fractional values; the first class is the minimum.
    # Its occurrence count is >= the number of unit coefficients.
    possibilities = []
    for h in range(1, 9):
        for u in range(2, 9):
            for r in range(3, h+1):
                for counts in compositions(h, r):
                    if counts[0] >= u:
                        possibilities.append((h, u, counts))
    assert possibilities
    assert min(h for h, u, counts in possibilities) == 4
    minimal = [item for item in possibilities if item[0] == 4]
    assert minimal == [(4, 2, (2, 1, 1))]
    pairs = [(a, b) for a in possibilities for b in possibilities
             if a[0]+b[0] <= 8]
    assert pairs == [(minimal[0], minimal[0])]

    # With exactly seven supported labels each, units must number two.
    seven = [item for item in possibilities if item[0]+item[1] == 7]
    assert seven and all(u == 2 for h, u, counts in seven)
    assert (7*7-2*2) % 2 == 1

    # For nine fractional occurrences the only split is 4+5.
    # Use the extremal count relation f*g=u*q+p*v to refine it.
    candidates = []
    for left in possibilities:
        for right in possibilities:
            h, u, ca = left
            k, v, cb = right
            if h != 4 or k != 5:
                continue
            f, p, g, q = ca[0], ca[-1], cb[0], cb[-1]
            if f*g == u*q+p*v:
                candidates.append((left, right))
    assert candidates == [
        ((4, 2, (2, 1, 1)), (5, 2, (2, 2, 1))),
        ((4, 2, (2, 1, 1)), (5, 2, (2, 1, 1, 1))),
    ]


def check_complement_parity_formulas():
    M, x, y = sp.symbols("M x y")
    assert sp.expand((x-M)*(y-M)
                     -(x*y-M*(x+y)+M*M)) == 0
    # The four odd class-pair products in the six-by-six case.
    counts = [2, 2, 1, 1]
    odd = {(i, j) for i, j in product(range(4), repeat=2)
           if counts[i]*counts[j] % 2}
    assert odd == {(2, 2), (2, 3), (3, 2), (3, 3)}
    assert counts[2]*counts[3]+counts[3]*counts[2] == 2
    assert counts[0]*counts[2]+counts[2]*counts[0] == 4
    assert counts[0]*counts[1] == 4


def check_repeated_middle_six_by_seven():
    a, b, x, y, M, p = sp.symbols("a b x y M p", positive=True)
    av, bv = [sp.Integer(1), a, x, M], [sp.Integer(1), b, y, M]
    ac, bc = [2, 2, 1, 1], [2, 2, 2, 1]
    multiplicities = Counter()
    for i, j in product(range(4), repeat=2):
        if i == j == 0:
            continue
        multiplicities[av[i]*bv[j]] += ac[i]*bc[j]
    expected = {w: 4 for w in [a, b, y, M, a*b, a*y]}
    expected.update({w: 2 for w in [a*M, x, x*b, x*y, M*b, M*y]})
    expected.update({M*x: 1, M*M: 1})
    assert multiplicities == Counter(expected)
    assert sum(multiplicities.values()) == 38
    odd_weights = {w for w, n in multiplicities.items() if n % 2}
    assert odd_weights == {M*x, M*M}
    for w in odd_weights:
        multiplicities[w] -= 1
    assert all(n % 2 == 0 for n in multiplicities.values())
    next_odd = {w for w, n in multiplicities.items() if (n//2) % 2}
    assert next_odd == {a*M, x, x*b, x*y, M*b, M*y}

    x_of_M = (1-M*M)/M
    assert sp.simplify(x_of_M.subs(M, 1-p)-p*(2-p)/(1-p)) == 0
    # For 0<p<1/4, (2-p)/(1-p) <= 7/3.
    assert sp.simplify(sp.Rational(7, 3)-(2-p)/(1-p)
                       -(4*p-1)/(3*(p-1))) == 0
    critical_b = sp.sqrt(3)/3
    assert sp.diff(b-b**3, b).subs(b, critical_b) == 0
    upper_bound = sp.Rational(7, 3)*(critical_b-critical_b**3)
    assert sp.simplify(upper_bound-14/(9*sp.sqrt(3))) == 0
    assert sp.simplify(upper_bound**2) == sp.Rational(196, 243) < 1

    b_squared = sp.simplify(M*(1-M)/x_of_M)
    assert sp.simplify(b_squared-M*M/(1+M)) == 0
    # From a*M=x*b, a+b=b*(x/M+1)=b/M^2.
    assert sp.simplify(x_of_M/M+1-1/M**2) == 0
    gap = (1+M-M*M)*(M**3+M*M-1)/(M*M*(1+M))
    assert sp.simplify(b_squared-x_of_M**2-gap) == 0
    assert sp.simplify(1-x_of_M*(1+M)-(M**3+M*M-1)/M) == 0


def main():
    checks = [
        check_cauchy_discrepancy,
        check_golden_trace_and_norm,
        check_difference_triple,
        check_nonmonic_cubic_obstruction,
        check_small_class_counts,
        check_complement_parity_formulas,
        check_repeated_middle_six_by_seven,
    ]
    for check in checks:
        check()
        print("PASS", check.__name__)
    print("All exact checks passed. The unrestricted conjecture is not proved.")


if __name__ == "__main__":
    main()
