"""Verify subset divisibility and the polynomial quadrature obstruction."""
from fractions import Fraction
from itertools import combinations
from math import factorial, isqrt, prod


def primes(n):
    return [p for p in range(2,n+1) if all(p%d for d in range(2,isqrt(p)+1))]


def check_sizes(n):
    sizes = [prod(p for p in primes(n) if (index-p)%n >= p-1) for index in range(n)]
    count = 0
    for r in range(1,n+1):
        bound = prod(p**(r-p+1) for p in primes(r))
        for chosen in combinations(sizes,r):
            product = prod(chosen)
            assert product%factorial(r) == 0 and product%bound == 0
            count += 1
    return count


def check_grid(denominator):
    grid = [Fraction(i,denominator) for i in range(denominator+1)]
    count = 0
    for s in range(1,len(grid)+1):
        for nodes in combinations(grid,s):
            coefficients = [Fraction(1)]
            for node in nodes:
                for _ in range(2):
                    right = [0,*coefficients]
                    left = [-node*x for x in coefficients]+[0]
                    coefficients = [a+b for a,b in zip(right,left)]
            for node in nodes:
                assert sum(a*node**i for i,a in enumerate(coefficients)) == 0
            assert sum(a/(i+1) for i,a in enumerate(coefficients)) > 0
            count += 1
    return count


if __name__ == "__main__":
    subsets = sum(check_sizes(n) for n in range(1,13))
    sets = sum(check_grid(d) for d in range(1,8))
    print(f"{subsets} face-count subsets and {sets} positive integral checks passed.")
