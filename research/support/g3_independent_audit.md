# Independent audit of the four-term midpoint-support theorem

**Date:** 7 December 2026. This is an audit record for `four_term_unfair_dice_theorem.md`, not a separate formalization. It describes exactly what was independently checked during the research session.

## Mathematical statement

The proof establishes fairness for

$$
A(X)=1+aX^r+X^m+X^{2m},\qquad 0<r<2m,\ r\ne m,
$$

whenever $a\ge0$ and a monic nonnegative cofactor makes the product Boolean. The midpoint coefficient can be removed as an assumption: in an arbitrary factor with support $\{0,r,m,2m\}$, normalization makes the endpoint coefficients 1, and the extremal-fraction reflection lemma forces the midpoint coefficient to be 1. Thus **every four-element support containing the midpoint of its endpoints is fair**. The theorem leaves arbitrary four-term supports and the general unfair-dice conjecture open.

## Analytic and combinatorial checks

The audit checked the following dependencies directly from the displayed formulas.

1. Algebraic integrality supplies a conjugate $\lambda$ with $1<|\lambda|\le3$. The upper bound follows from the finite conjugate-coefficient set and its diameter; it does not rely on a bound for any individual conjugated cofactor coefficient.
2. Every lattice column is occupied. Column minima are nonincreasing, drop depths are at least 3, and a period of length $m$ has total drop $r$. No coprimality assumption on $m,r$ is needed.
3. Every new binary drop word starts with 100, ends with 00, and has its 1s separated by at least three positions. The endpoint column belongs to both adjacent strips, and the two rows just below the old bottom remain zero there.
4. The Fourier filter, geometric-branch identities, Jensen bound, integration-by-parts polynomial, and strict constant $35R^3$ are consistent. Absolute Fourier summability justifies convolution against the bounded lattice arrays despite their infinite lattice support.
5. The first six and then nine product rows are forced to be 1 on every strip, including the endpoint. The first-step degeneracy in the nine-row lemma is explicitly resolved by a positive next cofactor entry.
6. Initial corrected difference vectors inherit at most six rows from the preceding strip. The finite list covers all new-word possibilities and all possible preceding widths once the maximal width is bounded.
7. The boundary contributions in rows 6, 7, and 8 have bounds 2, 1, and 0, respectively. These values are invariant under conjugation because the contributing new-word entries are binary.
8. After maximal widths 5 and above are excluded, the only positive excess $k-d$ is a width-4 strip preceded by a depth-3 drop. The width-4 certificates force its preceding strip to have width at most 2 and hence excess at most −1. Each such predecessor belongs to exactly one successor, so these cyclic pairs are disjoint. Their total excess, and that of all remaining strips, is nonpositive, contradicting $\sum(k-d)=m-r>0$.

No endpoint, cyclic indexing, period, or hidden coprimality gap was found.

## Independent exact certificate reconstruction

The verifier `audit_g3_nine_row_certificates.py` imports none of the certificate generator or case-generator code. It independently:

- enumerates admissible new words and inherited initial vectors and compares the complete canonical case sets with the saved certificate entries;
- expands $(1+y+y^2)^{-k}$ by the binomial expansion in $y+y^2$, a different formula from the generator;
- multiplies out the actual filter $(1-y)^2((1+y+y^2)^2-R^2y^2)^2$;
- constructs each squared absolute value using all ordered pairs of Laurent monomials and Chebyshev polynomials, independently of the generator's upper-triangle formula;
- transforms each saved rectangle directly to tensor Bernstein form with exact integer denominator clearing, independently of the generator's repeated dyadic subdivision;
- checks every Bernstein coefficient is nonnegative;
- checks all rectangles lie in the required domain, have pairwise disjoint interiors, and their exact areas sum to the full rectangle's area. Since there are finitely many closed rectangles, these checks imply complete coverage, including boundaries.

The earlier verifier `audit_g3_certificates.py` independently reconstructs the filter coefficients and checks all univariate interval certificates for widths 7 through 11.

| Certificate set | Distinct cases | Exact intervals or rectangles | Result |
|---|---:|---:|---|
| Widths 7–11 | 90 | 154 | Passed |
| Maximal widths 5 and 6 | 590 | 3493 | Passed |
| Width-4 predecessor restrictions | 32 | 145 | Passed |

The nine-row and width-4 verifier was rerun after the proof was consolidated, with the same successful outputs. NumPy object arrays contain Python arbitrary-precision integers. Floating point arithmetic is not used in acceptance tests. Both audit scripts locate their certificate files relative to their own paths.

Run:

```bash
python audit_g3_certificates.py
python audit_g3_nine_row_certificates.py
```

The finite certificate arguments are exact algebraic proofs relative to the explicitly displayed analytic estimates and case reductions. This is not a Lean kernel verification. No claim of novelty has been established.
