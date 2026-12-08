#!/usr/bin/env python3
"""Exact, solver-independent audit of the supplied degree-four pseudomoment.

Python standard library only.  Reconstructs the constraints from m=7,n=13;
no saved LP matrices, numerical optimization, or floating-point sign decisions.
Usage: python verify_pseudomoment.py [exact_pseudomoment_7_13.json]
"""
from __future__ import annotations
from fractions import Fraction
from itertools import combinations_with_replacement
from math import lcm
from pathlib import Path
import hashlib
import json
import sys

Monomial = tuple[int, ...]
Polynomial = dict[Monomial, int]

def add(p: Polynomial, q: Polynomial, scale: int = 1) -> Polynomial:
    r = dict(p)
    for z, v in q.items():
        r[z] = r.get(z, 0) + scale * v
        if not r[z]:
            del r[z]
    return r

def multiply(p: Polynomial, q: Polynomial) -> Polynomial:
    r: Polynomial = {}
    for z, v in p.items():
        for w, t in q.items():
            u = tuple(sorted(z + w))
            r[u] = r.get(u, 0) + v * t
    return {z: v for z, v in r.items() if v}

def degree(p: Polynomial) -> int:
    return max(map(len, p), default=0)

def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)

def verify(path: Path) -> dict:
    data = json.loads(path.read_text())
    require((data['m'], data['n'], data['level']) == (7, 13, 4), 'Wrong dimensions')
    m, n, level = 7, 13, 4
    zero_b = {m, n - m}
    names = [('a', i) for i in range(1, m)] + [
        ('b', j) for j in range(1, n) if j not in zero_b]
    require(data['names'] == [list(v) for v in names], 'Wrong variable names')
    index = {v: i for i, v in enumerate(names)}
    one: Polynomial = {(): 1}
    def coefficient(family: str, i: int, top: int) -> Polynomial:
        if i in (0, top):
            return one
        if (family, i) not in index:
            return {}
        return {(index[family, i],): 1}
    a = [coefficient('a', i, m) for i in range(m + 1)]
    b = [coefficient('b', j, n) for j in range(n + 1)]
    c: list[Polynomial] = []
    for k in range(m + n + 1):
        p: Polynomial = {}
        for i in range(max(0, k - n), min(m, k) + 1):
            p = add(p, multiply(a[i], b[k - i]))
        c.append(p)
    forbidden = [z for k in (m, n) for z in c[k] if z]
    require(data['forbidden_monomials'] == [list(z) for z in forbidden],
            'Incorrect forced-zero monomials')
    def valid(z: Monomial) -> bool:
        return not any(all(z.count(i) >= f.count(i) for i in set(f))
                       for f in forbidden)
    def reduce_poly(p: Polynomial) -> Polynomial:
        return {z: v for z, v in p.items() if valid(z)}
    monomials = [z for d in range(level + 1)
                 for z in combinations_with_replacement(range(len(names)), d)
                 if valid(z)]
    rational = {tuple(z): Fraction(s) for z, s in data['moments']}
    require(len(rational) == len(data['moments']), 'Duplicate moment')
    require(set(rational) == set(monomials), 'Missing or extra moments')
    denominator = lcm(*(v.denominator for v in rational.values()))
    moments = {z: v.numerator * (denominator // v.denominator)
               for z, v in rational.items()}
    require(moments[()] == denominator, 'Normalization fails')
    def value(p: Polynomial) -> int:
        require(degree(p) <= level, 'Degree exceeds four')
        return sum(v * moments[z] for z, v in p.items())
    seen_eq: set = set()
    seen_pos: set = set()
    def equation(p: Polynomial) -> None:
        p = reduce_poly(p)
        key = tuple(sorted(p.items()))
        if not p or key in seen_eq:
            return
        seen_eq.add(key)
        require(value(p) == 0, f'Equality failed: {key}')
    def positive(p: Polynomial) -> None:
        p = reduce_poly(p)
        key = tuple(sorted(p.items()))
        if not p or key in seen_pos:
            return
        seen_pos.add(key)
        require(value(p) >= 0, f'Nonnegativity failed: {key}')

    generators: list[Polynomial] = []
    for k in range(1, m + n):
        if k in (m, n):
            generators.extend({z: 1} for z in c[k] if z)
        else:
            generators.append(add(multiply(c[k], c[k]), c[k], -1))
    for ai in range(m + 1):
        for bj in range(n + 1):
            w = multiply(a[ai], b[bj])
            if w:
                generators.append(multiply(w, add(one, c[ai + bj], -1)))
    for p in generators:
        if not p:
            continue
        for z in monomials:
            if len(z) > level - degree(p):
                break
            equation(multiply(p, {z: 1}))

    literals = [{(i,): 1} for i in range(len(names))] + [
        {(): 1, (i,): -1} for i in range(len(names))]
    small_boxes = [one]
    for d in range(1, level + 1):
        for ids in combinations_with_replacement(range(len(literals)), d):
            p = one
            for i in ids:
                p = multiply(p, literals[i])
            positive(p)
            if d <= level - 2:
                small_boxes.append(p)
    for z in monomials:
        positive({z: 1})
    for ck in c[1:-1]:
        if not ck:
            continue
        p = add(one, ck, -1)
        for q in small_boxes:
            if degree(p) + degree(q) <= level:
                positive(multiply(p, q))

    overlap_poly: Polynomial = {}
    for i in range(m + 1):
        overlap_poly = add(overlap_poly, multiply(a[i], b[i]))
    overlap = Fraction(value(reduce_poly(overlap_poly)), denominator)
    require(overlap > Fraction(9, 5), 'Overlap is not greater than 9/5')
    require(str(overlap) == data['overlap'], 'Stored overlap is incorrect')
    difference = add(a[1], b[1], -1)
    square = Fraction(value(reduce_poly(multiply(difference, difference))), denominator)
    require(square < Fraction(-1, 8), 'Claimed square-positivity failure is absent')
    require(len(seen_eq) + 1 == 1255, 'Unexpected equality count')
    require(len(seen_pos) == 52637, 'Unexpected inequality count')
    return {
        'verified': True,
        'verification_method': 'Standard-library exact integer/rational arithmetic; constraints regenerated',
        'artifact_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'm': m, 'n': n, 'level': level,
        'moments': len(moments), 'equalities_including_normalization': len(seen_eq) + 1,
        'nonnegativity_constraints': len(seen_pos),
        'common_denominator_bits': denominator.bit_length(),
        'overlap_exact': str(overlap), 'overlap_decimal_for_display': float(overlap),
        'overlap_strictly_greater_than': '9/5',
        'square_expectation_exact': str(square),
        'square_expectation_decimal_for_display': float(square),
        'square_expectation_strictly_less_than': '-1/8',
        'warning': 'A pseudomoment is not a polynomial factorization or a counterexample to unfair dice.'
    }

if __name__ == '__main__':
    file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('exact_pseudomoment_7_13.json')
    try:
        result = verify(file)
    except (ValueError, KeyError, OSError) as exc:
        print(f'VERIFICATION FAILED: {exc}', file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(result, indent=2))
