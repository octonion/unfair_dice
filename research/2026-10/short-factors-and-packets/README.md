# Positive short factors and packet minors

The [first-zero argument](short-factor-exclusion.md) excludes a nonnegative nonzero cofactor for $A(x)=\prod_{i=1}^r(1+u_i x^d)+x^k$, where $r\ge2$, $d\ge1$, $k>rd$ and every $u_i>0$. The proof treats the quadratic boundary $u_1+u_2=1$ separately. The [packet calculation](packet-minors.md) distinguishes strict total positivity indexed by depth and coefficient from a negative Toeplitz minor of a single packet. Alexander Dvorsky's trinomial packet formulas provide the starting point for that calculation.

A separate [interval-factorization proof](../reflection-lemmas/interval-factorization.md) applies the reflection argument of Christopher D. Long’s Monthly Problem 12531 solution for every support length and for more than two summands. The mixed-radix classification of additive systems is attributed there to de Bruijn.

Run `python3 verify.py` for exact checks of the coefficient bounds, selected mixed minors, the negative Toeplitz determinant and the mixed-radix examples.
