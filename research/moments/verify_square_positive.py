#!/usr/bin/env python3
"""Exact, solver-independent audit of a square-positive fourth-order pseudomoment.

Python standard library only.  Reconstructs the constraints from m=7,n=13;
no saved LP matrices, numerical optimization, or floating-point sign decisions.
Usage: python verify_square_positive.py [exact_square_positive_7_13.json]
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
    require(overlap == Fraction(6, 5), 'Overlap is not exactly 6/5')
    require(str(overlap) == data['overlap'], 'Stored overlap is incorrect')
    difference = add(a[1], b[1], -1)
    weighted_square = multiply(multiply(a[1], b[1]), multiply(difference, difference))
    localized_value = Fraction(value(reduce_poly(weighted_square)), denominator)
    require(localized_value < 0, 'Expected weighted-square failure absent')
    require(len(seen_eq) + 1 == 1255, 'Unexpected equality count')
    require(len(seen_pos) == 52637, 'Unexpected inequality count')

    require(denominator == int(data['denominator']), 'Incorrect common denominator')
    require(rational[(0, 6)] == Fraction(204963850809, 4398046511104), 'Conditioning mass')
    require(rational[(0, 0)] + rational[(6, 6)] - 2*rational[(0, 6)] ==
            Fraction(50201224237, 549755813888), 'Unweighted square')
    for key in ('local_square_failure', 'simple_local_square_failure'):
        example = data[key]
        require(example['g'] == [[[0,6],1]], 'Unexpected local weight')
        linear = {tuple(z): v for z, v in example['q']}
        require(degree(linear) == 1, 'Local test must be linear')
        test = multiply({(0,6): 1}, multiply(linear, linear))
        exact = Fraction(value(reduce_poly(test)), denominator)
        require(exact == Fraction(example['value']) < 0, 'Invalid weighted square')
    # Exact bare moment-matrix certificate.
    basis = [z for z in monomials if len(z) <= 2]
    N = len(basis)
    M = [[moments.get(tuple(sorted(u+v)), 0) for v in basis] for u in basis]
    J = data['gram_principal_indices']
    require(len(J) == len(set(J)) and all(0 <= j < N for j in J), 'Bad principal indices')
    removed = [j for j in range(N) if j not in J]
    kernels = [{int(j): int(v) for j,v in row} for row in data['kernel_polynomials']]
    require(len(kernels) == len(removed), 'Wrong kernel count')
    for q in kernels:
        require(all(0 <= j < N for j in q), 'Bad kernel coordinate')
        require(all(sum(row[j]*v for j,v in q.items()) == 0 for row in M), 'Kernel identity fails')
    # Independence on the omitted coordinates implies complementarity.
    K = [[Fraction(q.get(j,0)) for j in removed] for q in kernels]
    for j in range(len(K)):
        p = next((i for i in range(j,len(K)) if K[i][j]), None)
        require(p is not None, 'Dependent proposed kernel vectors')
        K[j],K[p]=K[p],K[j]
        pivot=K[j][j]
        K[j]=[v/pivot for v in K[j]]
        for i in range(j+1,len(K)):
            r=K[i][j]
            K[i]=[u-r*v for u,v in zip(K[i],K[j])]
    H = [[M[i][j] for j in J] for i in J]
    R = data['gram_preconditioner']
    r = len(J)
    require(len(R)==r and all(len(row)==r for row in R), 'Wrong preconditioner dimensions')
    require(all(isinstance(v,int) for row in R for v in row), 'Noninteger preconditioner')
    # Q=R H R^T.  Strict symmetric diagonal dominance with positive diagonal
    # proves Q positive definite.  Hence R is invertible and H is positive
    # definite.  Together with the verified kernel this proves M >= 0.
    RH = [[sum(R[i][k]*H[k][j] for k in range(r) if R[i][k]) for j in range(r)] for i in range(r)]
    Q = [[sum(RH[i][k]*R[j][k] for k in range(r) if R[j][k]) for j in range(r)] for i in range(r)]
    require(all(Q[i][j]==Q[j][i] for i in range(r) for j in range(i)), 'Nonsymmetric transformed matrix')
    margins = [Q[i][i]-sum(abs(Q[i][j]) for j in range(r) if j != i) for i in range(r)]
    require(min(margins)>0, 'Exact diagonal-dominance certificate fails')
    require(min(margins) == int(data['gram_diagonal_dominance_margin_min']), 'Margin mismatch')
    require((N,r) == (143,139) and set(range(17)) <= set(J), 'Unexpected Gram ranks')
    return {
        'verified': True,
        'verification_method': 'Regenerated constraints; standard-library exact integer/rational arithmetic',
        'artifact_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'm':m,'n':n,'level':level,'moments':len(moments),
        'equalities_including_normalization':len(seen_eq)+1,
        'nonnegativity_constraints':len(seen_pos),
        'common_denominator_bits':denominator.bit_length(),
        'overlap_exact':str(overlap),
        'gram_dimension':N,'gram_rank':r,'gram_nullity':N-r,
        'gram_psd_verified':True,
        'preconditioned_diagonal_dominance_margin_min':str(min(margins)),
        'weighted_square_polynomial':'a_1*b_1*(a_1-b_1)^2',
        'weighted_square_value_exact':str(localized_value),
        'weighted_square_value_for_display':float(localized_value),
        'warning':'Not a factorization. The bare Gram matrix is positive semidefinite, but full localized positivity fails.'
    }

if __name__ == '__main__':
    file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('exact_square_positive_7_13.json')
    try:
        result = verify(file)
    except (ValueError, KeyError, OSError) as exc:
        print(f'VERIFICATION FAILED: {exc}', file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(result, indent=2))
