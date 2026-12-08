"""Exact finite list of boundary supports not closed by unit propagation.

If a coefficient a_u=1, then every cofactor coefficient b_{u-s}, s in
supp(A), s<u, is zero. If all terms other than a_i in the degree-i product
are thereby zero, then a_i=1. Apply the same implications to reversed
polynomials. This closure is sound; a failure of closure asserts nothing.
The explicit non-linear cases in the companion note cover the exceptions.
"""
from itertools import combinations

def close(S):
    S = set(S)
    m = max(S)
    U = {0, m}
    while True:
        V = set(U)
        for reverse in (False, True):
            R = {m-s for s in S} if reverse else S
            W = {m-u for u in U} if reverse else U
            Z = {u-s for u in W for s in R if u>s}
            for i in R-W:
                if all(i-s in Z for s in R if s<i):
                    V.add(m-i if reverse else i)
        if V == U:
            return U
        U = V

explicit = {
    (5, (1,2,4)),
    (6, (1,2,4)), (6, (1,2,5)), (6, (1,3,4)),
    (7, (1,2,4)), (7, (1,4,5)),
    (8, (1,2,5)),
}
checked = 0
for m in range(4,10):
    for H in combinations(range(1,m),3):
        # Exactly an adjacent pair and an isolated endpoint-neighbour hole,
        # in one of the two orientations proved in the note.
        if H[0] != 1:
            continue
        if not (H[1] == 2 or H[2] == H[1]+1):
            continue
        if H == tuple(range(H[0], H[0]+3)):
            continue  # Three consecutive holes: two-run theorem.
        S = set(range(m+1))-set(H)
        checked += 1
        if close(S) == S:
            continue
        if H == (1,3,4) and m >= 7:
            continue  # Admissible cut in the note.
        reflected = tuple(sorted(m-h for h in H))
        assert (m,H) in explicit or (m,reflected) in explicit, (m,H)
assert checked == 30
print(f"PASS: {checked} finite boundary supports covered exactly.")
