#!/usr/bin/env python3
"""Exact checks accompanying the unfair-dice finite-completion research note.

Requires Python 3.10+ and SymPy.  Run:
    python arithmetic_completion_audit.py

The computations check the explicit quartic example, a norm/reciprocal
identity, and elementary shared-digit support inequalities.  They are not
an implementation of, or a claimed proof of, the full unfair-dice conjecture.
All polynomial arithmetic and sign certificates below are exact.
"""
from __future__ import annotations

import itertools
import json
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import sympy as sp

A, X = sp.symbols('a x')
F = sp.Poly(A**4 + 4*A - 1, A, domain=sp.ZZ)


def horner_interval(coefficients: Sequence[int], lo: Fraction,
                    hi: Fraction) -> tuple[Fraction, Fraction]:
    """Interval Horner evaluation; coefficients are in descending order."""
    low = high = Fraction(0)
    for coefficient in coefficients:
        products = (low*lo, low*hi, high*lo, high*hi)
        low = min(products) + int(coefficient)
        high = max(products) + int(coefficient)
    return low, high


def isolate_quartic(bits: int = 160) -> tuple[Fraction, Fraction]:
    """Isolate the unique positive root using rational bisection."""
    lo, hi = Fraction(0), Fraction(1, 4)
    def f(t: Fraction) -> Fraction:
        return t**4 + 4*t - 1
    assert f(lo) < 0 < f(hi)
    for _ in range(bits):
        mid = (lo + hi)/2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return lo, hi


def bit(n: int, b: int, k: int, paired: bool) -> int:
    if sp.gcd(b, k) != 1:
        raise ValueError('This branch convention requires coprime b and k.')
    j = (n * pow(k, -1, b)) % b
    threshold = 0 if j == 0 else k if j == 1 else j*k+b
    return int(n >= threshold or (paired and n in (2*k, 3*k)))


def branch_check(b: int = 5, k: int = 31,
                 cutoff: int = 450, paired: bool = True) -> dict:
    lo, hi = isolate_quartic()
    q: list[sp.Poly] = []
    first_negative = None
    zero_indices = []
    at_222 = None
    for n in range(cutoff+1):
        p = sp.Poly(bit(n, b, k, paired), A, domain=sp.ZZ)
        if n >= b:
            p -= sp.Poly(A, A)*q[n-b]
        if n >= k:
            p -= q[n-k]
        p = p.rem(F)
        q.append(p)
        if p.is_zero:
            zero_indices.append(n)
            bounds = Fraction(0), Fraction(0)
        else:
            bounds = horner_interval([int(c) for c in p.all_coeffs()], lo, hi)
            if bounds[0] <= 0 <= bounds[1]:
                raise AssertionError(f'Insufficient sign isolation at n={n}')
            if bounds[1] < 0 and first_negative is None:
                first_negative = n
        if n == 222:
            at_222 = {'polynomial_mod_f': str(p.as_expr()),
                      'lower': str(bounds[0]), 'upper': str(bounds[1]),
                      'approximate': float((bounds[0]+bounds[1])/2)}
    return {'b': b, 'k': k, 'cutoff': cutoff, 'paired_deviation': paired,
            'first_negative_index': first_negative,
            'nonnegative_through': first_negative-1 if first_negative else cutoff,
            'exact_zero_indices_before_first_negative':
                [n for n in zero_indices if first_negative is None or n < first_negative],
            'coefficient_222': at_222}


def norm_check() -> dict:
    # Different example: a^3+3a-1=0; b=5, k=31.
    f = sp.Poly(A**3+3*A-1, A)
    b, k = 5, 31
    y, z = 1+X**k, X**b
    norm = sp.Poly(y**3+3*z**2*y+z**3, X)
    v = y**2 - A*z*y + (A**2+3)*z**2
    identity_remainder = sp.Poly(sp.expand((y+A*z)*v-norm.as_expr()), A).rem(f)
    assert identity_remainder.is_zero
    reciprocal = sp.Poly.from_list(list(reversed(norm.all_coeffs())), X)
    g = sp.gcd(norm, reciprocal)
    assert g.degree() == 0
    return {'parameter_minimal_polynomial': str(f.as_expr()),
            'norm_polynomial': str(norm.as_expr()),
            'degree': norm.degree(),
            'reciprocal_gcd': str(g.as_expr()),
            'norm_identity_verified': True,
            'no_unit_circle_roots_certified': True,
            'finite_automaton_reachability_not_run': True}


def main() -> None:
    # A quartic over F_3 is irreducible iff it has no linear root and no
    # monic irreducible quadratic factor.
    mod3 = sp.Poly(F.as_expr(), A, modulus=3)
    assert all(mod3.eval(j) % 3 for j in range(3))
    irreducible_quadratics = (A**2+1, A**2+A+2, A**2+2*A+2)
    assert all(not mod3.rem(sp.Poly(g, A, modulus=3)).is_zero
               for g in irreducible_quadratics)
    beta_test = Fraction(-33,20)**4+4*Fraction(-33,20)-1
    assert beta_test == Fraction(-30079,160000) < 0
    # For k >= 5b, the threshold is <= (5/4)*4^(1/5) < 33/20.
    threshold_gap = Fraction(33,20)**5-Fraction(3125,256)
    assert threshold_gap == Fraction(72893,3200000) > 0

    canonical = branch_check(paired=False)
    paired = branch_check(paired=True)
    assert canonical['first_negative_index'] == 222
    assert paired['first_negative_index'] == 397

    # Coupling of the SAME digits at two sample evaluation points.
    r = Fraction(1,2)
    for digits in itertools.product((0,1), repeat=10):
        z1 = sum((e*r**t for t,e in enumerate(digits)), Fraction(0))
        z2 = sum((e*(-r)**t for t,e in enumerate(digits)), Fraction(0))
        assert 0 <= z1-z2 <= 2*r/(1-r*r)

    report = {
        'scope': 'Exact auxiliary checks; not a proof of the full conjecture.',
        'quartic': {
            'minimal_polynomial': str(F.as_expr()),
            'irreducible_mod_3': True,
            'positive_root_interval': [str(t) for t in isolate_quartic()],
            'negative_conjugate_test_f_minus_33_over_20': str(beta_test),
            'threshold_fifth_power_gap': str(threshold_gap),
            'uniform_exclusion_range': 'Every integer b >= 1 and k >= 5*b',
        },
        'canonical_branch': canonical,
        'paired_deviation_branch': paired,
        'hyperbolic_norm_example': norm_check(),
        'shared_digit_examples_checked_exactly': 2**10,
    }
    output = Path(__file__).with_name('arithmetic_completion_audit_results.json')
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({
        'quartic_irreducible_mod_3': True,
        'canonical_first_negative': canonical['first_negative_index'],
        'paired_first_negative': paired['first_negative_index'],
        'paired_q222': paired['coefficient_222']['approximate'],
        'norm_reciprocal_gcd': report['hyperbolic_norm_example']['reciprocal_gcd'],
        'results_file': str(output),
    }, indent=2))


if __name__ == '__main__':
    main()
