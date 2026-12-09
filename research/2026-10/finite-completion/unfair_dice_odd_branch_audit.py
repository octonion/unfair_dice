#!/usr/bin/env python3
"""Exact checks for canonical odd-spacing unfair-dice branches.

Uses only Python's standard library. These checks supplement the algebraic
proof of canonical-branch extinction; they do NOT prove extinction of every
admissible branch or the unfair-dice conjecture.

Run: python3 unfair_dice_odd_branch_audit.py
"""
from __future__ import annotations
from fractions import Fraction
from math import comb, gcd
import json

F = Fraction


def truncated_packet(p: int, length: int, a: Fraction) -> Fraction:
    """Sum_{i=0}^length binom(p+i,p) (-a)^i; an empty sum is zero."""
    return sum((F(comb(p + i, p)) * (-a) ** i
                for i in range(length + 1)), F(0))


def canonical_branch(b: int, k: int, a: Fraction, stop: int,
                     paired_deviation: bool = False) -> list[Fraction]:
    """Compute q_n from the explicitly prescribed Boolean output sequence."""
    if b < 3 or b % 2 != 1 or k <= b or gcd(b, k) != 1:
        raise ValueError("Require odd b >= 3, k > b, and gcd(b,k)=1")
    if not 0 < a < 1 or stop < 0:
        raise ValueError("Require 0 < a < 1 and nonnegative stop")
    if paired_deviation and b < 5:
        raise ValueError("The paired deviation is defined here for b >= 5")
    inv_k = pow(k, -1, b)
    q: list[Fraction] = []
    for n in range(stop + 1):
        j = (n * inv_k) % b
        threshold = j * k + (b if j >= 2 else 0)
        r = int(n >= threshold)
        if paired_deviation and n in (2 * k, 3 * k):
            r += 1
        assert r in (0, 1)
        q.append(F(r) - (a * q[n - b] if n >= b else 0)
                 - (q[n - k] if n >= k else 0))
    return q


def terminal_formula(k: int, a: Fraction) -> Fraction:
    return (truncated_packet(0, k, a)
            - truncated_packet(1, k + 1, a)
            + truncated_packet(2, k + 1, a) - 1 + a)


def H(a: Fraction) -> Fraction:
    return 70*a**5 - 46*a**4 + 22*a**3 - 9*a**2 + 3*a - 1


def first_negative(q: list[Fraction]) -> int | None:
    return next((n for n, value in enumerate(q) if value < 0), None)


def main() -> None:
    rho = F(6, 13)
    # Exact rational margins used in the proof.
    assert (1 - rho*(1+rho)**2)/(1+rho)**3 == F(31, 6859)
    assert F(211, 131072) < F(31, 6859)
    assert H(rho) == F(3377, 371293)
    # Taylor coefficients H(rho+t), in ascending degree.
    coeffs = [F(3377,371293), F(186879,28561), F(69183,2197),
              F(14566,169), F(1502,13), F(70)]
    assert all(c > 0 for c in coeffs)
    for t in [F(0), F(1,100), F(1,7), F(1)]:
        assert H(rho+t) == sum((c*t**i for i,c in enumerate(coeffs)),F(0))

    identity_pairs = 0
    local_pairs = 0
    for b in range(3, 14, 2):
        for k in range(b+1, 65):
            if gcd(b,k) != 1:
                continue
            a = F(3,7)
            N = (b+2)*k+b
            q = canonical_branch(b,k,a,N)
            assert q[N] == terminal_formula(k,a), (b,k)
            identity_pairs += 1
            if b >= 5 and k > 5*b:
                assert q[4*k+5*b] == -H(a), (b,k)
                assert first_negative(q) is not None
                local_pairs += 1

    theorem_samples = 0
    for b in [5,7,9,11]:
        k = 6*b+1
        N = (b+2)*k+b
        for a in [F(1,100), F(1,10), F(1,4), F(2,5), rho,
                  F(47,100), F(1,2), F(3,4), F(99,100)]:
            q = canonical_branch(b,k,a,N)
            witness = N if a <= rho else 4*k+5*b
            assert q[witness] < 0, (b,k,a,witness)
            qp = canonical_branch(b,k,a,N,True)
            assert qp[N] - q[N] == a+(-a)**(k+1)
            theorem_samples += 1

    b,k,a = 5,31,F(1,4)
    base = canonical_branch(b,k,a,450)
    changed = canonical_branch(b,k,a,450,True)
    assert first_negative(base) == 222
    assert first_negative(changed) == 397
    assert all(x >= 0 for x in changed[:397])
    assert changed[222] == F(3172839980678042989,18446744073709551616)
    print(json.dumps({
        'all_checks_passed': True,
        'terminal_identity_parameter_pairs': identity_pairs,
        'local_polynomial_parameter_pairs': local_pairs,
        'theorem_and_deviation_samples': theorem_samples,
        'example': {'b':b,'k':k,'a':str(a),
                    'canonical_first_negative':first_negative(base),
                    'paired_first_negative':first_negative(changed),
                    'paired_coefficient_at_222':str(changed[222]),
                    'paired_coefficient_at_397':str(changed[397])},
        'scope':'Finite exact checks; the general conjecture is not proved.'
    },indent=2))


if __name__ == '__main__':
    main()
