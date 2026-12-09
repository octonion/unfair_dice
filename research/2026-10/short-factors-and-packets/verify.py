"""Finite exact checks for the short factors, packet minors and interval examples."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod


def det(matrix):
    if len(matrix) == 1:
        return matrix[0][0]
    return sum((-1)**j * x * det([row[:j] + row[j+1:] for row in matrix[1:]])
               for j, x in enumerate(matrix[0]))


def packet(a, depth, c):
    if c < 0:
        return F(0)
    partial = sum((-1)**i * comb(depth+i, i)*a**i for i in range(c))
    return (-1)**c * ((1+a)**(-depth-1) - partial)


def check_packets():
    checks = 0
    for a in (F(1,3), F(1,2), F(3,2)):
        toeplitz = [[packet(a, 2, 2+i-j) for j in range(4)] for i in range(4)]
        assert det(toeplitz) == -a**9 / (1+a)**6
        for size in (1,2,3):
            for depths in combinations(range(5), size):
                for columns in combinations(range(5), size):
                    assert det([[packet(a, j, c) for c in columns] for j in depths]) > 0
                    checks += 1
    return checks


def check_coefficients():
    count = 0
    for r in range(2, 6):
        for parts in product(range(1, 4), repeat=r):
            for slack in (0,1,3):
                u = [F(v, sum(parts)+slack) for v in parts]
                if r == 2:
                    alpha, beta = sum(u), prod(u)
                    assert 2*beta < alpha**2
                    if alpha == 1:
                        assert beta <= F(1,4)
                else:
                    penultimate = sum(prod(c) for c in combinations(u, r-1))
                    assert prod(u) + sum(u)*penultimate < sum(u)
                count += 1
    return count


def check_digit_sets():
    count = 0
    for radices in ((2, 3, 2), (2, 3, 5), (3, 2, 2, 2), (2, 2, 2)):
        digits = [[i * prod(radices[:j]) for i in range(base)]
                  for j, base in enumerate(radices)]
        for assignment in product((0, 1), repeat=len(digits)):
            supports = []
            for label in (0,1):
                blocks = [block for block, chosen in zip(digits, assignment) if chosen == label]
                supports.append([sum(t) for t in product(*blocks)])
            totals = sorted(a+b for a,b in product(*supports))
            assert totals == list(range(prod(radices)))
            count += 1
    return count


if __name__ == "__main__":
    print(f"{check_coefficients()} elementary-symmetric coefficient checks")
    print(f"{check_packets()} positive mixed minors and 3 negative Toeplitz determinants")
    print(f"{check_digit_sets()} unique interval decompositions")
