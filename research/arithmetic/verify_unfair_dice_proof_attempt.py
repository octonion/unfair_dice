#!/usr/bin/env python3
"""Exact checks accompanying the unfair-dice proof-attempt research note.

Requires Python 3 and SymPy.  Run normally for exact symbolic checks.
Run with --exhaustive-supports to replay the bounded C++ support search;
that optional check also requires g++.

These checks do not prove the unrestricted conjecture.  The proofs are
in coefficient_fields.md.
"""

from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import argparse
import subprocess
import tempfile

import sympy as sp


def check_scalar_complements():
    x = sp.symbols("x")
    b, c = 1 - x, 1 - x + x**2
    f = x**3 - x**2 + 2*x - 1
    g = x**4 - 3*x**3 + 5*x**2 - 4*x + 1
    assert sp.expand(x*c + x - 1) == f
    assert sp.expand(b*c + c*c - 1) == g
    assert sp.expand(g - (x-2)*f) == x*x + x - 1
    assert sp.Poly(f, x).is_irreducible
    assert sp.discriminant(f, x) == -23
    assert sp.gcd(f, g) == 1
    assert sp.expand(x*c + x*b - 1) == (sp.Poly((x-1)*(x*x-x+1), x).as_expr())
    assert sp.expand((1+x)*c - 1) == x**3


def check_cubic_branch_identities():
    a, k, p, r = sp.symbols("a k p r")
    U, F, V, G, H = sp.symbols("U F V G H")
    minimal = a**3 - (k+p+1)*a**2 + (k+r+1)*a - 1
    b, c = 1-a, a*a-(p+1)*a+1
    expression = (U+a*F)*(V+b*G+c*H)
    reduced = sp.rem(expression, minimal, a)
    C = U*V + U*G + U*H + F*H
    D = F*G - U*H - k*F*H
    L = F*V - U*G - p*U*H - r*F*H
    assert sp.expand(reduced - C - a*L - (a-a*a)*D) == 0
    P, Q, R = sp.symbols("P Q R")
    assert sp.expand((P+Q+R)*R - (Q+R)**2 - (P*R-Q*Q-Q*R)) == 0


def check_second_cubic_branch():
    a, q, P, Q, R = sp.symbols("a q P Q R")
    U, F, V, G, H = sp.symbols("U F V G H")
    minimal = a**3 - P*a*a - Q*a - R
    b, c = 1-a, a*a+(q-1)*a+1-q
    lam, eta = P+q-1, -P-Q
    D = F*G-U*H-lam*F*H
    L = F*V-U*G+q*U*H-eta*F*H
    constant = U*V+U*G+(1-q)*U*H+R*F*H
    expression = (U+a*F)*(V+b*G+c*H)
    reduced = sp.rem(expression, minimal, a)
    assert sp.expand(reduced-constant-a*L-(a-a*a)*D) == 0
    conic = V*H-G*G+(lam+q)*G*H-(lam*q+eta)*H*H
    assert sp.expand(F*conic-H*L-(q*H-G)*D) == 0


def check_small_support_count_reductions():
    # (unit, minimum, maximum, other) class cardinalities.
    classes = [(u, f, p, h)
               for u in range(2, 7) for f in range(u, 7)
               for p in range(1, 7) for h in range(7)
               if u+f+p+h <= 6]
    assert all(u == 2 and h <= 1 for u, f, p, h in classes)
    residual = set()
    for left in classes:
        for right in classes:
            u, f, p, h = left
            v, g, q, j = right
            if f*g != u*q+p*v or (h == 0 and j == 0):
                continue
            residual.add((left, right))
    five = (2, 2, 1, 0)
    six = (2, 2, 1, 1)
    assert residual == {(five, six), (six, five), (six, six)}

    # With class counts (2,2,1,1), only the four singleton
    # products survive modulo two; unit/middle contributions total four.
    labels_a = ["unit", "a", "x", "M"]
    labels_b = ["unit", "b", "y", "M"]
    counts = [2, 2, 1, 1]
    odd = {(labels_a[i], labels_b[j]) for i in range(4)
           for j in range(4) if counts[i]*counts[j] % 2}
    assert odd == {("x", "y"), ("x", "M"), ("M", "y"), ("M", "M")}
    assert counts[0]*counts[2]+counts[2]*counts[0] == 4
    assert counts[2]*counts[3]+counts[3]*counts[2] == 2

    M, x, y, a, b, z = sp.symbols("M x y a b z")
    assert sp.expand((x-M)*(y-M) - (x*y-M*(x+y)+M*M)) == 0
    assert sp.expand(a*z+M*(1-a) - (M+a*(z-M))) == 0


def check_false_extension_and_support_example():
    x = sp.symbols("x")
    P, Q, R, S = 1, x**4+x**5, x*x+x**3, x*x
    assert sp.expand(P*Q-R*S) == 0
    assert {2} < {2, 3}
    assert not ({0} & {2, 3}) and not ({4, 5} & {2, 3})

    A = (0, 2, 3, 8)
    B = (0, 2, 3, 4, 7, 9, 13, 14)
    rows = defaultdict(list)
    for i in A:
        for j in B:
            rows[i+j].append((i, j))
    assert max(map(len, rows.values())) == 2
    unit_a, unit_b = set(), set()
    for pairs in rows.values():
        if len(pairs) == 1:
            i, j = pairs[0]
            unit_a.add(i)
            unit_b.add(j)
    assert unit_a == {0, 8}
    assert unit_b == {0, 13, 14}
    assert all(len(rows[i+j]) == 1 for i in unit_a for j in unit_b)
    assert set(A) & set(B) == {0, 2, 3}
    assert set(rows[5]) == {(2, 3), (3, 2)}
    a, b = sp.symbols("a b")
    deficit = 1 - (a*(1-b)+b*(1-a))
    assert sp.expand(deficit - ((1-a)*(1-b)+a*b)) == 0


def check_stronger_support_counterexample():
    S = {0, 2, 5}
    T = {0, 2, 4, 6, 7, 8, 10, 11, 15, 16, 17, 18, 19, 22, 23, 25, 28, 31}
    rows = defaultdict(list)
    for i in S:
        for j in T:
            rows[i+j].append((i, j))
    assert max(map(len, rows.values())) == 2
    assert {k for k, cells in rows.items() if len(cells) == 1} == {0, 5, 31, 36}
    U = {i for cells in rows.values() if len(cells) == 1 for i, j in cells}
    V = {j for cells in rows.values() if len(cells) == 1 for i, j in cells}
    assert U == {0, 5} and V == {0, 31}
    assert all(len(rows[i+j]) == 1 for i in U for j in V)
    expected = {(0, 0): {0, 2}, (0, 31): {0}, (5, 0): {0}, (5, 31): {-3, 0}}
    for u in U:
        for v in V:
            assert {i-u for i in S} & {j-v for j in T} == expected[u, v]

    divisor = sum(1 << i for i in S)
    remainder = (1 << 0) ^ (1 << 5) ^ (1 << 31) ^ (1 << 36)
    quotient = 0
    while remainder and remainder.bit_length() >= divisor.bit_length():
        shift = remainder.bit_length() - divisor.bit_length()
        quotient ^= 1 << shift
        remainder ^= divisor << shift
    assert remainder == 0
    assert {j for j in range(quotient.bit_length()) if quotient >> j & 1} == T
    a = Fraction(1, 2)
    b2, b7 = 1-a, a
    b4 = 1-a*b2
    assert a*b7+b4 == 1
    b6 = 1-a*b4
    b8 = 1-a*b6
    b10 = 1-a*b8
    assert a*b10+b7 == Fraction(53, 64)


def check_quartic_coordinate_identities():
    a, r, z, L, K, T, S, W, e = sp.symbols("a r z L K T S W e")
    UV, UG, UH, UJ, FV, FG, FH, FJ = sp.symbols("UV UG UH UJ FV FG FH FJ")
    b, c = 1-a, 1-a+a*a
    d = 1-a*c-r*a-z*b
    Y = L+e
    minimal = -sp.expand(a*d+L*a*c+K*a*b+T*a+S*b+W*c+Y*d-1)
    assert sp.Poly(minimal, a).LC() == 1
    expression = UV+b*UG+c*UH+d*UJ+a*FV+a*b*FG+a*c*FH+a*d*FJ
    reduced = sp.rem(expression, minimal, a)
    fh = UJ-e*FJ
    fg = UH+(K-W)*FJ
    fv = UG+(r-z)*fh+(-L*(r-z)+T-S)*FJ
    norm = 1-Y*(1-z)-S-W
    wanted = UV+UG+UH+(1-z)*UJ+norm*FJ
    assert sp.expand(reduced.subs({FH: fh, FG: fg, FV: fv}, simultaneous=True)-wanted) == 0

    b, q, R, n0, T, K, e = sp.symbols("b q R n0 T K e")
    a = 1-b
    d = b**3-q+R*b
    minimal = sp.expand(b*d-n0+T*b+K*b*b-e*d)
    expression = UV+b*UG+b*b*UH+d*UJ+a*FV+a*b*FG+a*b*b*FH+a*d*FJ
    reduced = sp.rem(expression, minimal, b)
    fh = UJ+(1-e)*FJ
    fg = UH+fh+K*FJ
    fv = UG+fg+R*fh+T*FJ
    wanted = UV+fv-q*fh-n0*FJ
    assert sp.expand(reduced.subs({FH: fh, FG: fg, FV: fv}, simultaneous=True)-wanted) == 0

    # Exact rational-series expansions in the final epsilon=1 branch.
    y, delta, T = sp.symbols("y delta T")
    j = 1+y+delta
    g = 1/j+y-y*y*j
    v = g/j+y*g-y*y+T*y**3*j
    # Give delta the conservative filtration weight two and y weight one.
    # The actual proof has order(delta) >= 2f+1, a stronger restriction.
    h, D = sp.symbols("h D")
    e_series = sp.series((g-1).subs({y: h, delta: D*h**2}), h, 0, 4).removeO()
    assert sp.expand(e_series-(-D*h**2+2*D*h**3-2*h**3)) == 0
    q_series = sp.series((v-1).subs({y: h, delta: D*h**2}), h, 0, 4).removeO()
    assert sp.expand(q_series-2*e_series-(T+1)*h**3) == 0
    assert sp.expand((1-b)*(b**3+1-b)+b*b-(1-(1-b)*b*(2-b*b))) == 0


def check_bessel_defect_matrix():
    s, e, K, r, T = sp.symbols("s e K r T", nonzero=True)
    g = s*s+e*s+K
    v = (s+e)*g+r*s+T
    # Columns are tJ,tH,tG in the orthogonal basis J,H,G,V.
    A = sp.Matrix([[0, -K, -T], [1, -e, -r], [0, 1, -e], [0, 0, 1]])
    weights = sp.diag(1, s, g, v)
    L = A.T*weights*A
    # Rows are the scalar products with J,H,G, divided by j=J(1).
    projections = sp.Matrix([[0, s, 0], [-K, -e*s, g], [-T, -r*s, -e*g]])
    R = projections.T*sp.diag(1, 1/s, 1/g)*projections
    wanted = sp.Matrix([
        [s-K*K/s-T*T/g, -e*(s+K)-T*r*s/g, -r*s+K*g/s-e*T],
        [-e*(s+K)-T*r*s/g, K*(K+1)+e*s-r*r*s*s/g, K*T],
        [-r*s+K*g/s-e*T, K*T, T*T+T+r*(r+1)*s-K*g/s]])
    assert all(sp.simplify(entry) == 0 for entry in L-R-wanted)
    assert sp.simplify(wanted[2, 2].subs({e: 1, K: 2, r: 1, T: -1})+2+4/s) == 0


def check_tensor_stabilization_example():
    """Audit the algebra on Q(a), a^3=2, at depth 3=d.

    A=1+a*x, B=1-a*x+a^2*x^2, C=1+2*x^3.
    This is a rational-product example for the algebraic theorem only;
    it is not a candidate nonnegative Boolean factorization.
    """
    depth, degree = 3, 3
    rows = []
    for total in product(range(4), repeat=depth):
        row = [0]*9
        for left in product(range(2), repeat=depth):
            right = tuple(total[i]-left[i] for i in range(depth))
            if any(j < 0 or j > 2 for j in right):
                continue
            ea, eb = sum(left), sum(right)
            va = 2**(ea//degree)
            vb = (-1)**sum(j == 1 for j in right) * 2**(eb//degree)
            row[3*(ea % degree) + eb % degree] += va*vb
        if all(n in (0, 3) for n in total):
            row[0] -= 2**sum(n == 3 for n in total)
        if any(row):
            rows.append(row)
    matrix = sp.Matrix(rows)
    assert matrix.rank() == degree*degree-degree == 6

    # Independently check every row lies in the multiplication kernel.
    for row in rows:
        image = [0, 0, 0]
        for i in range(3):
            for j in range(3):
                image[(i+j) % 3] += row[3*i+j] * 2**((i+j)//3)
        assert image == [0, 0, 0]

    u, v, s, t = sp.symbols("u v s t")
    xx, yy = [1, u, v], [1, s, t]
    independent = matrix.T.rref()[1]
    equations = [sum(rows[k][3*i+j]*xx[i]*yy[j]
                     for i in range(3) for j in range(3))
                 for k in independent]
    actual = sp.groebner(equations, v, t, s, u, order="lex")
    expected_equations = [v-u*u, t-u*u, s-u, u**3-2]
    expected = sp.groebner(expected_equations, v, t, s, u, order="lex")
    assert all(actual.reduce(e)[1] == 0 for e in expected_equations)
    assert all(expected.reduce(e)[1] == 0 for e in equations)


def exhaustive_support_check():
    # CPP_SOURCE is embedded below, so the deliverable is self-contained.
    with tempfile.TemporaryDirectory(prefix="unfair_dice_support_") as folder:
        source = Path(folder)/"check.cpp"
        executable = Path(folder)/"check"
        source.write_text(CPP_SOURCE)
        subprocess.run(["g++", "-O3", "-o", str(executable), str(source)], check=True)
        result = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
        print(result.stdout, end="")
        assert "max-two collided patterns=1846105 survivors=2" in result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exhaustive-supports", action="store_true")
    args = parser.parse_args()
    checks = [check_scalar_complements, check_cubic_branch_identities,
              check_second_cubic_branch, check_small_support_count_reductions,
              check_false_extension_and_support_example,
              check_stronger_support_counterexample,
              check_quartic_coordinate_identities, check_bessel_defect_matrix,
              check_tensor_stabilization_example]
    for check in checks:
        check()
        print("PASS", check.__name__)
    if args.exhaustive_supports:
        exhaustive_support_check()
        print("PASS exhaustive_support_check")
    print("All requested exact checks passed. This is not a proof of the unrestricted conjecture.")


# Embedded bounded-search source is inserted during preparation of the note.
CPP_SOURCE = '#include <iostream>\n#include <vector>\nusing namespace std;\nint main(){int N=14;long long count=0, surv=0;vector<vector<int>>sets;for(int mask=1;mask<(1<<N);mask++){vector<int>s{0};for(int j=0;j<N;j++)if(mask>>j&1)s.push_back(j+1);if(s.size()>2)sets.push_back(s);}for(int ia=0;ia<(int)sets.size();ia++)for(int ib=ia;ib<(int)sets.size();ib++){auto&a=sets[ia];auto&b=sets[ib];int r[30]={};bool bad=0;for(int x:a){for(int y:b)if(++r[x+y]>2){bad=1;break;}if(bad)break;}if(bad)continue;bool coll=0;for(int k=0;k<=2*N;k++)if(r[k]==2)coll=1;if(!coll)continue;count++;bool u[15]={},v[15]={};for(int x:a)for(int y:b)if(r[x+y]==1)u[x]=v[y]=1;for(int x:a)for(int y:b)if(u[x]&&v[y]&&r[x+y]==2)bad=1;if(bad)continue;surv++;if(surv<=15){cout<<"S ";for(int x:a)cout<<x<<\',\';cout<<" T ";for(int y:b)cout<<y<<\',\';cout<<\'\\n\';}}cout<<"max-two collided patterns="<<count<<" survivors="<<surv<<\'\\n\';}\n'

if __name__ == "__main__":
    main()
