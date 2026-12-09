#!/usr/bin/env python3
"""Exact checks for the unfair-dice reciprocal-defect exploration.

Run with Python 3 and SymPy: python verify_certificates.py
No optimization solver, network access, or floating-point arithmetic is used.

The leaf equations are from David Zhang's public answer:
https://mathoverflow.net/questions/339137/
This script reconstructs and verifies the displayed degree-(7,13) leaf;
it does not reproduce or certify Zhang's full computational search.
"""
from __future__ import annotations

from math import comb
import sympy as s


def require_zero(expression: s.Expr, message: str) -> None:
    """Check a polynomial identity by exact expansion."""
    if s.expand(expression) != 0:
        raise AssertionError(message)


def reverse(poly: s.Expr, variable: s.Symbol) -> s.Expr:
    p = s.Poly(poly, variable)
    return s.expand(sum(p.nth(k) * variable**(p.degree()-k)
                        for k in range(p.degree()+1)))


def bernstein_coefficients(poly: s.Expr, var: s.Symbol, degree: int):
    p = s.Poly(poly, var)
    if degree < p.degree():
        raise ValueError("Bernstein degree is too small")
    return [s.factor(sum(p.nth(j) * s.Rational(comb(k, j), comb(degree, j))
                         for j in range(min(k, p.degree())+1)))
            for k in range(degree+1)]


def verify_leaf() -> None:
    X, x, y, u, v, w, z, t = s.symbols('X x y u v w z t')
    f = [x+u-1, x*u+v-1, x*v+y+w-1, x*w+y*u-1,
         y*v+z-1, x*z+y*w-1, y*z+u-1, v+t-1,
         x*t+w-1, x+y*t+z-1, x+y-1, y+t-1]
    identity = (2*x*f[0]-2*f[1]+f[2]+(2-x)*f[7]-f[8]
                +(1-2*x)*f[10]+(2*x-2)*f[11])
    require_zero(identity-1, 'Linear-cofactor certificate failed')

    A = 1+x*X+y*X**3+X**7
    B = 1+u*X+v*X**2+w*X**3+z*X**5+t*X**9+X**11+X**13
    C = s.Poly(A*B, X)
    active = [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 16]
    for k, fk in zip(active, f):
        require_zero(C.nth(k)-1-fk, f'Leaf reconstruction failed at {k}')
    gaps = {15, 17, 19}
    for k in range(21):
        if k not in active:
            require_zero(C.nth(k)-(0 if k in gaps else 1),
                         f'Constant coefficient mismatch at {k}')

    Q = s.Poly(A*reverse(B, X), X)
    require_zero(Q.as_expr()*reverse(Q.as_expr(), X)
                 -C.as_expr()*reverse(C.as_expr(), X), 'Twin identity failed')
    defect = sum((Q.nth(k)-1)**2 for k in range(21))-3
    ideal_identity = sum((C.nth(k)+(0 if k in gaps else 1)-2)
                         *(C.nth(k)-(0 if k in gaps else 1))
                         for k in range(21))
    require_zero(defect-ideal_identity, 'Quartic ideal identity failed')

    # Exactly the four linear equations f1=f8=f11=f12=0.
    linear_substitution = {y:1-x, u:1-x, v:1-x, t:x}
    q = [s.expand(Q.nth(k).subs(linear_substitution)) for k in range(21)]
    F = s.expand(sum((a-1)**2 for a in q)-3)
    alpha = 2-x*(1-x)**2
    beta = 1+2*x-x**2
    K = 6*x**4-12*x**3+13*x**2-4*x+3
    L = s.expand(K-s.Rational(2,5)*(alpha**2+beta**2))
    decomposition = (s.Rational(5,2)*(w-s.Rational(2,5)*alpha)**2
                     +s.Rational(5,2)*(z-s.Rational(2,5)*beta)**2
                     +2*(x-s.Rational(1,2))**2*(w**2+z**2)
                     +2*x*(1-x)*w*z+L)
    require_zero(F-decomposition, 'Defect lower-bound identity failed')
    coefficients = bernstein_coefficients(L, x, 6)
    expected = [s.Rational(1), s.Rational(1,3), s.Rational(6,25),
                s.Rational(9,25), s.Rational(41,75),
                s.Rational(17,15), s.Rational(14,5)]
    if coefficients != expected:
        raise AssertionError(f'Unexpected Bernstein coefficients: {coefficients}')
    bernstein = sum(coefficients[k]*comb(6,k)*x**k*(1-x)**(6-k)
                    for k in range(7))
    require_zero(L-bernstein, 'Bernstein expansion failed')
    assert min(coefficients) == s.Rational(6,25)
    # For 0 <= x <= 1 and w,z >= 0 every other term is nonnegative.
    print('PASS: seven-equation certificate, linear cofactors, identity = 1.')
    print('PASS: exact reconstruction of the 7+13 leaf; gap set {15,17,19}.')
    print('PASS: quartic reciprocal-defect identity.')
    print('PASS: leaf defect >= 6/25; energy >= 81/25 > 3.')
    print('      Bernstein coefficients:', coefficients)


def verify_spectral_example() -> None:
    X, a, b, c, d, h, k = s.symbols('X a b c d h k')
    H = b**4-14*b**2+8*b+1
    lo, hi = s.Rational(698,1000), s.Rational(699,1000)
    assert H.subs(b,lo)>0 and H.subs(b,hi)<0
    # H'(b)=4b^3-28b+8 is strictly negative on [lo,hi].
    assert 4*hi**3-28*lo+8 < 0
    # Hence the specified root in this interval exists and is unique.
    # Set a=sqrt(2b), c=sqrt(2b-1). H(b)=0 yields 2ac=b^2+1.
    F = 1+c*X+b*X**2+a*X**3+X**4
    G = F.subs(X,-X)
    relations = [a**2-2*b, c**2-(2*b-1), 2*a*c-(b**2+1)]
    ideal = s.groebner(relations, a,c,b,order='lex')
    product = s.Poly(s.expand(F*G-(1+X**2+X**4+X**8)), X)
    for coefficient in product.all_coeffs():
        assert ideal.reduce(coefficient)[1] == 0
    C = (1+X)*(1+X**2+X**4+X**8)
    Q = s.expand((1+X)*F*reverse(G,X))
    # The reciprocal product identity follows before imposing the relations.
    require_zero(Q*reverse(Q,X)
                 -((1+X)*F*G)*reverse((1+X)*F*G,X),
                 'Spectral product identity failed')
    expected_q = [1,1-d,h-d,h+d*(1-b),k+d*(1-b),
                  k-d*(1-b),h-d*(1-b),h+d,1+d,1]
    sub = {d:a-c,h:2*b-a*c,k:3+b**2-4*b}
    for i, value in enumerate(expected_q):
        error = s.expand(s.Poly(Q,X).nth(i)-s.sympify(value).subs(sub))
        assert ideal.reduce(error)[1] == 0
    assert [s.Poly(C,X).nth(i) for i in range(10)] == [1,1,1,1,1,1,0,0,1,1]

    # Rational interval bounds proving strict positivity without numerics.
    # 1.181<a<1.183 and .629<c<.631, hence .55<d<.554<.56.
    assert s.Rational(1181,1000)**2 < 2*lo
    assert s.Rational(1183,1000)**2 > 2*hi
    assert s.Rational(629,1000)**2 < 2*lo-1
    assert s.Rational(631,1000)**2 > 2*hi-1
    hfun = 2*b-(b**2+1)/2
    kfun = 3+b**2-4*b
    assert hfun.subs(b,lo)>s.Rational(65,100)
    assert hfun.subs(b,hi)<s.Rational(66,100)
    assert kfun.subs(b,hi)>s.Rational(69,100)
    assert kfun.subs(b,lo)<s.Rational(70,100)
    assert s.Rational(56,100)*(1-lo) < s.Rational(17,100)
    # Every displayed Q coefficient exceeds .09; q1 lies strictly below 1.
    assert s.Rational(65,100)-s.Rational(56,100) == s.Rational(9,100)
    print('PASS: exact two-gap spectral example; every Q coefficient > 9/100.')
    print('      C=1+X+X^2+X^3+X^4+X^5+X^8+X^9.')
    print('      This is not an unfair factorization: G has negative coefficients.')


def verify_support_obstruction() -> None:
    S, T = {0,1,4}, {0,1,2,5,7}
    sums = {i+j for i in S for j in T}
    differences = {i-j for i in S for j in T}
    assert sums == set(range(12))-{10}
    assert differences == set(range(-7,5))
    assert [(i,j) for i in S for j in T if i+j==4] == [(4,0)]
    assert [(i,j) for i in S for j in T if i+j==7] == [(0,7)]
    print('PASS: one-gap support pattern with saturated barriers and no difference gap.')
    print('      It is not weight-realizable: coefficients 9 and 5 force b_1=0.')


def main() -> None:
    verify_leaf()
    verify_spectral_example()
    verify_support_obstruction()
    print('ALL EXACT CHECKS PASSED')


if __name__ == '__main__':
    main()
