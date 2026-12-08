"""Exact certificate for a positive, non-Boolean spectral twin of a Boolean C.

This is not an unfair-dice counterexample: one original factor has negative
coefficients. No floating-point computation is used in the certificate.
"""
import sympy as s

x, t = s.symbols("x t")
f = t**8 + 36*t**6 + 70*t**4 - 28*t**2 + 1
lo, hi = s.Rational(199, 1000), s.Rational(1, 5)
assert f.subs(t, lo) > 0 > f.subs(t, hi)
# f'=8t(t^6+27t^4+35t^2-7), whose bracket is increasing for t>0.
assert (t**6 + 27*t**4 + 35*t**2 - 7).subs(t, hi) < 0

v = (1+t*t)/2
h = (t**4-6*t*t+1)/(8*t)
assert 1-6*hi**2 > 0  # numerator of h is positive on the interval
assert 3*hi**4-1 < 0  # numerator of h' is 3t^4-6t^2-1<0
assert h.subs(t, lo) < s.Rational(1, 2)
assert 1-hi**2 > s.Rational(1, 2)
# Thus h>0, v>1/2>h, 1-t^2>1/2>h, and 0<t<1.

q = [1, 1+t, t+v, v+h, 1-t*t+h, 1-t*t-h, v-h, v-t, 1-t, 1]
Q = sum(qj*x**j for j, qj in enumerate(q))
C = (1+x)*(1+x*x+x**4+x**8)
a, c = (t+1/t)/2, (1/t-t)/2
b = a*a/2
H = x**4 + a*x**3 + b*x*x + c*x + 1

def star(P, degree):
    return s.expand(x**degree * P.subs(x, 1/x))

def zero_mod_f(P):
    for coefficient in s.Poly(s.together(P), x).all_coeffs():
        numerator, _ = s.fraction(s.cancel(coefficient))
        assert s.rem(numerator, f, t) == 0

zero_mod_f(H*H.subs(x, -x) - (1+x*x+x**4+x**8))
zero_mod_f(Q - (1+x)*star(H, 4)*H.subs(x, -x))
zero_mod_f(Q*star(Q, 9) - C*star(C, 9))
zero_mod_f(sum(q)-8)
zero_mod_f(sum(qj*qj for qj in q)-8)

mod_factors = {
    3: [t**4+t-1, t**4-t-1],
    11: [t**2+3, t**6+4*t**2+4],
}
for p, factors in mod_factors.items():
    assert s.Poly(s.prod(factors)-f, t, modulus=p).is_zero
    assert all(s.Poly(g, t, modulus=p).is_irreducible for g in factors)
# Proper factor degrees modulo 3: {4}; modulo 11: {2,6}. Disjoint.
assert {4}.isdisjoint({2, 6})
# Signature (4, 2) of Q(t), using the square variable.
u = s.symbols("u")
quartic = s.Poly(u**4 + 36*u**3 + 70*u**2 - 28*u + 1, u)
assert quartic.as_expr().subs(u, t**2) == f
assert quartic.count_roots(-s.oo, 0) == quartic.count_roots(0, s.oo) == 2

# The displayed factorization is not nonnegative: c decreases on this interval,
# and even c(hi)>1, so [(1+x)H(-x)]_1=1-c<0.
assert c.subs(t, hi) > 1
print("PASS: exact spectral identity, positivity interval, irreducibility, and negative original factor.")
