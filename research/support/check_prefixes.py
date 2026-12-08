"""Independent necessary-condition test for the small three-hole supports.

Both orientations use the same A. Their cofactor prefixes are deliberately
independent, so even a SAT result need not extend to a factorization.
"""

from itertools import combinations

import z3


def check(m, holes):
    solver = z3.SolverFor("QF_NRA")
    A = [1] + [0 if i in holes else z3.Real(f"a{i}") for i in range(1, m)] + [1]
    supported = [A[i] for i in range(1, m) if i not in holes]
    for value in supported:
        solver.add(value > 0, value <= 1)
    solver.add(z3.Or(*[v < 1 for v in supported]))
    for side, factor in enumerate((A, A[::-1])):
        # At degree m the leading term has already used all available mass.
        # Therefore B_j can be positive only when the reflected index is a hole.
        missing = {m - i for i in holes} if side else set(holes)
        B = [1] + [z3.Real(f"b{side}_{j}") if m - j in missing else 0 for j in range(1, m + 1)]
        for i in range(1, m + 1):
            solver.add(B[i] >= 0, B[i] <= 1)
            c = sum(factor[j] * B[i - j] for j in range(i + 1))
            solver.add(z3.Or(c == 0, c == 1))
    return solver.check()


def main():
    counts = [0, 0]
    survivors = set()
    for m in range(4, 12):
        for holes in combinations(range(1, m), 3):
            a, b, c = holes
            isolated = b - a >= 2 and c - b >= 2
            boundary = m <= 9 and a == 1 and c != 3 and (b == 2 or c == b + 1)
            if not (isolated or boundary):
                continue
            counts[int(boundary)] += 1
            result = check(m, holes)
            if result == z3.sat:
                survivors.add((m, holes))
            elif result != z3.unsat:
                raise RuntimeError((m, holes, result))
    if counts != [126, 30] or survivors != {(5, (1, 2, 4)), (5, (1, 3, 4))}:
        raise ValueError((counts, survivors))
    print("Prefix relaxation: 154 UNSAT, 2 SAT (degree-five trinomial and its reversal).")


if __name__ == "__main__":
    main()
