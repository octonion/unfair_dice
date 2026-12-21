# Unfair dice and Boolean polynomial factorization

If two independent, finitely supported integer-valued dice give every attainable sum the same probability, must each die be uniform on its support?

In the polynomial formulation, $A$ and $B$ are monic with nonnegative real coefficients and $C=AB$ has coefficients in $\{0,1\}$. Fairness means that both factors also have coefficients in $\{0,1\}$. **The unrestricted conjecture remains open in this work.**

## Results from 7 December 2026

| Hypothesis or question | Result and proof |
| --- | --- |
| One factor has four supported exponents including the midpoint of its endpoints | [Fair for all spacings](research/support/four_term_unfair_dice_theorem.md), with no bound on the other degree. The midpoint coefficient is forced to be one. |
| One factor has at most three holes after translation and division by its own exponent gcd | [Fair in every degree](research/support/three_hole_unfair_dice_theorem.md). The endpoint-run lemma also allows arbitrarily many gaps. |
| The coefficients lie in a totally real field | [Fair by the trace and norm argument](research/arithmetic/two_papers.md). This excludes every placement of the proposed golden-ratio weights. |
| One factor uses a single fractional value, possibly repeated | [Fair against at most two distinct fractional values](research/arithmetic/coefficient_fields.md). With three opposite values the degree-four case is also excluded. The non-totally-real cubic case with repetitions remains open. |
| Each sum has at most two representations (R2) | [Any counterexample needs at least nine fractional labels in total](research/arithmetic/two_papers.md) and at least three distinct fractional values per die. Equality would require a specific six-by-seven support profile. Its existence is unresolved. |
| Does positivity plus the autocorrelation identity suffice? | [An exact degree-nine example](research/support/arithmetic_and_galois.md) disproves that relaxation. One underlying factor has a negative coefficient, so the example gives no unfair dice. |

A **fractional label** is one occurrence of a coefficient strictly between zero and one. Several labels can have the same value. With just **one occurrence** on one die, [the other needs at least four distinct fractional values](research/arithmetic/two_papers.md) in any counterexample.

The [support report](research/support/research_report.md) surveys the Fourier and arithmetic arguments. Extensions include [three forced blocks](research/support/gq_forced_rows_lemma.md) and [an explicit separation bound](research/support/general_boolean_block_separation.md). The [fixed-size arithmetic note](research/arithmetic/fixed_size.md) explains why compressing tensor equations leaves unbounded heights. See also [tensor stabilization](research/arithmetic/coefficient_fields.md) and [the missing overlap bound](research/support/unfair_dice_global_obstruction.md). The [minimum-coefficient note](research/2026-12/minimum-coefficient/README.md) gives a one-factor form of the tensor reduction. A counterexample would give admissible factorizations with a positive coefficient of size $D^{-\kappa}$ in every large degree $D$. The $\varepsilon$-unfair families of Nguyen Xuan, Pham and Pham already reach coefficients near $12/D^2$, although their overlap is exactly one. The [Galois-orbit note](research/2026-12/galois-orbits/README.md) organizes the arithmetic by field degree. A counterexample over a degree-$d$ field needs total complex-place energy excess at least $d/2$, and the complex cubic case reduces to one explicit inequality in the norms of the coefficients of $AB^*$. Positivity of both factors is necessary there: a degree-three example satisfies every other condition.

## Reproduce the checks

Run from the repository root with [uv](https://docs.astral.sh/uv/) and `g++` on the path.

```sh
uv run --python 3.13 --with numpy==2.4.2 --with sympy==1.14.0 --with z3-solver==5.5.0.0 python verify_all.py
```

With those dependencies installed, `python verify_all.py` also works. Leave Python assertions enabled. The [driver](verify_all.py) rebuilds the four support certificates in a temporary directory, requires byte equality, verifies both moment witnesses and runs the symbolic checks, prefix tests and bounded C++ search. No commercial solver is needed.

The [audit record](AUDIT.md) gives coverage counts, corrections, external proof replays and their limits. These AI-assisted research proofs have no claim of priority or peer review. The external Lean check covers the trinomial input. The new all-degree arguments are written proofs with exact finite checks.

## Earlier work on overlap

Two exact witnesses at factor degrees 7 and 13 show why the [box inequalities](research/moments/global_overlap_research_note.md) and even [unweighted square positivity](research/moments/square_positive_research_note.md) allow overlap greater than one. Tensor powers amplify the gap. The stronger witness fails an explicit weighted square. The [reflection note](research/moments/positive_reflection_note.md) gives an equivalent cubic moment inequality that remains open.

The original [Gurobi](gurobi/) and [Hexaly](hexaly/) search programs remain available. The [exploratory moment computations](research/numerical_experiments/) were inconclusive and play no role in the proofs.

[Generalized crossing criterion and exhaustive small-support check](research/support/generalized_crossing.md).

[October 2026 research sources and verification code](research/2026-10/README.md).
