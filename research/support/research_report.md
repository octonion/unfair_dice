# Unfair dice: results of a support and arithmetic investigation

**7 December 2026**

## Outcome

The unrestricted unfair dice conjecture was not resolved in this attempt. No counterexample to the conjecture was found.

The attempt produced two substantial restricted results, with mathematical cross-checks and exact finite certificates:

1. **Every four-term support containing its midpoint.** In particular, if
   $$
   A(X)=1+aX^r+X^m+X^{2m},\qquad
   0<r<2m,\quad r\ne m,\quad a\ge0,
   $$
   and $B$ is monic with nonnegative coefficients and $AB$ is a $0$-$1$ polynomial, then both factors are $0$-$1$ polynomials. More generally, the coefficient of $X^m$ may initially be any positive number: the extremal fractional-index argument forces it to be one. Thus the theorem covers every four-term support $\{0,r,m,2m\}$. There is no restriction on the degree of $B$, and no remaining restriction on the ratio $r/m$.

2. **At most three holes in either factor's support.** After translation and division of support exponents by their common divisor, if either factor's support omits at most three integers between its endpoints, the factorization is fair. Again, the other factor's degree is unrestricted. The argument combines elementary support deductions, small exact combinatorial checks, and Ghidelli's established theorem for the single support $\{0,2,5\}$.

There is also an exact obstruction to a proposed stronger spectral statement: a strictly positive non-Boolean polynomial $Q$, with algebraic-integer coefficients and endpoint coefficients one, can satisfy the complete identity $QQ^*=CC^*$ for a Boolean polynomial $C$. This is **not** a counterexample to unfair dice. It identifies precisely why preserving the nonnegativity of both original factors matters.

These are research proofs and exact computer-assisted arguments, not new Lean formalizations. Their novelty has not been established by an exhaustive literature review.

## 1. The conjecture and the prior research baseline

We use the polynomial formulation:
$$
A,B\in\mathbb R_{\ge0}[X]\text{ monic},\qquad
C=AB\in\{0,1\}[X]
\quad\Longrightarrow\quad
A,B\in\{0,1\}[X].
$$
Remove initial monomials. Then $A(0)=B(0)=1$, all factor coefficients lie in $[0,1]$, and they are algebraic integers because they are elementary symmetric functions of selected roots of the monic integer polynomial $C$.

The earlier moment relaxations are background only. The [numerical experiments](../numerical_experiments/) did not settle feasibility of the fully localized fourth-degree square-positive relaxation.

For $F^*(X)=X^{\deg F}F(1/X)$, put
$$
Q=AB^*,\qquad N=C(1),\qquad
M=|\operatorname{supp}Q|.
$$
Then
$$
QQ^*=CC^*,\qquad
\sum_jq_j=\sum_jq_j^2=N,\qquad M\ge N.
$$
Equality $M=N$ is equivalent to $Q$ being Boolean. Moreover, if $Q$ is Boolean, its coefficient $q_{\deg B}=\sum_i a_i b_i$ equals one. Thus $a_i b_i=0$ for every $i>0$, and induction in the coefficient equations for $AB$ makes both factors Boolean. A hypothetical counterexample therefore has $M>N$.

An especially useful variant is the **rational-twin criterion**: rational coefficients of $Q$ already imply fairness. They are algebraic integers, hence integers, and
$\sum q_j(q_j-1)=0$ makes every nonnegative coefficient zero or one.

## 2. The four-term theorem

The complete proof is in **four_term_unfair_dice_theorem.md**. The certificate archive includes its generators, independent verifiers, and all saved certificates.

This result extends the moving-strip and Fourier method of Alessandro Baravelli's November 20 trinomial paper [1]. The original theorem covers $1+aX^r+X^m$; the present argument addresses the additional unit term $X^{2m}$.

For a concrete example, no polynomial
$$
1+aX^{11}+bX^{17}+X^{34},\qquad a,b>0,
$$
can occur as one factor of a nonnegative monic factorization of a Boolean polynomial unless $a=b=1$, however large the other factor is.

To see why the midpoint coefficient is automatically one, take $r<m$. If it were fractional, it would be the last fractional coefficient. The last-fraction reflection lemma would require its reflection at the midpoint itself to be a hole, a contradiction. For $r>m$, reverse first.

### 2.1 An expanding conjugate

By reversal, it suffices to consider $0<r<m$. Suppose $0<a<1$. Integrality gives a conjugate $\lambda$ with $R=|\lambda|>1$. The cofactor recurrence makes every $b_n$ an element of $\mathbb Z[a]$.

There is a useful uniform upper bound as well. Let $D$ be the finite set of conjugated cofactor coefficients, including zero. Positivity in the original embedding implies
$$
1-\lambda D\subseteq D+D+D.
$$
Since $0,1\in D$, taking diameters gives
$$
1<R\le3.
$$
This uses information from the actual factorization, beyond an abstract collection of algebraic integers.

### 2.2 Positivity creates a periodic strip structure

Lift coefficients to
$$
b_{i,j}=b_{im+jr}.
$$
They satisfy
$$
b_{i,j}+b_{i-1,j}+b_{i-2,j}
   +a b_{i,j-1}=c_{i,j}\in\{0,1\}.
$$
The lowest occupied row in each column is nonincreasing. Whenever it drops, the newly exposed coefficients form a binary word beginning $100$, ending $00$, and with ones separated by at least three positions.

Thus every drop has depth $d\ge3$. Across a period, strip widths sum to $m$, and drop depths sum to $r$. A widest strip has width
$$
k\ge 3m/r>3.
$$

The first few coefficient equations on such a strip imply
$$
a^2(1-3a)\ge0.
$$
Since the rational number $1/3$ is not an algebraic integer,
$$
0<a<1/3.
$$

The crucial positivity extension is that **nine product rows are forced to equal one on every strip**, through its final column. This is stronger than the initial three-row recurrence and is what permits the last finite configurations to be closed.

### 2.3 A uniform Fourier bound

Write
$$
G(y)=1+y+y^2,\quad
F(y,z)=G(y)+\lambda z,\quad
P(y)=(1-y)^2\bigl(G(y)^2-R^2y^2\bigr)^2.
$$
The proof establishes
$$
\left\|\widehat{\frac{P}{F}}\right\|_{\ell^1(\mathbb Z^2)}
<35R^3
\qquad(1\le R\le3).
$$

The numerator cancels the potential singularities on the torus. A weighted Cauchy–Schwarz estimate, exact geometric-series identities, and a polynomial constant-term calculation give the stated constant. This bound applies to column differences because their product-side forcing has coefficients in $\{-1,0,1\}$.

The first three rows exclude all strip widths at least twelve. Six rows reduce widths seven through eleven to finitely many univariate polynomial inequalities. Nine rows reduce maximal widths five and six, and selected width-four transitions, to finitely many bivariate polynomial inequalities.

### 2.4 Exact certificates and the final counting argument

Write $t=\cos(\arg\lambda)$. The relevant squared moduli are integer polynomials in $R,t$. The certificates cover their entire domains by rational rectangles, on each of which a necessary strict inequality fails. Acceptance uses nonnegative Bernstein coefficients and exact integer or rational arithmetic.

| Part | Distinct cases | Intervals or rectangles | Failed regions |
|---|---:|---:|---:|
| Widths $7,\ldots,11$ | 90 | 154 | 0 |
| Maximal widths $5,6$ | 590 | 3,493 | 0 |
| Width $4$, depth $3$, predecessor width $3$ or $4$ | 32 | 145 | 0 |

The bivariate verifier was independently implemented without importing the certificate generator. It reconstructs the cases, filter coefficients, squared moduli, Bernstein coefficients, and exact coverage of every rectangle.

The remaining counting contradiction is short. Every strip now has $k\le4$ and $d\ge3$. Its excess $k-d$ can be positive only for $(k,d)=(4,3)$. The last certificates show that such a strip must be preceded by a strip of width at most two; that predecessor has excess at most $-1$. Pair each positive-excess strip with its predecessor. The pairs are disjoint, and every unpaired strip has nonpositive excess. Therefore
$$
\sum(k-d)\le0.
$$
But periodicity gives
$$
\sum(k-d)=m-r>0.
$$
This contradiction excludes $0<a<1$. Reversal completes the whole stated family.

## 3. The support theorem: at most three missing exponents

The complete assembled proof is in **three_hole_unfair_dice_theorem.md**. Its finite verifiers use exact combinatorial deductions.

Here a “hole” means a zero coefficient at an integer strictly between the normalized support endpoints. It does not mean a fractional coefficient. For instance, the theorem covers a degree-100 factor supported everywhere except $\{1,37,38\}$, with every supported interior coefficient initially allowed to be any positive real number.

The principal elementary deductions are:

- If the first fractional coefficient of $A$ is $a_f$, then $b_f=1-a_f>0$. The leading unit coefficient of $A$ forces $a_{m-f}=0$.
- Applying the same observation to reversed factors shows that the reflection of the last fractional index is also a hole.
- If $a_u=1$ and $a_s>0$, with $s<u$, then $b_{u-s}=0$, because the coefficient of degree $u$ already contains $a_u b_0=1$.
- If $a_i=1$ and $a_{i+1}>0$, then a supported $a_{m-1}$ must equal one. Otherwise the first reversed cofactor coefficient is positive and creates an extra contribution at a unit coefficient.

These unit coefficients progressively force zeros in the cofactor. Once $b_1,\ldots,b_m$ vanish, the first $m+1$ product coefficients are exactly those of $A$, proving fairness.

### 3.1 A broader bounded-gap theorem

There is a useful statement allowing arbitrarily many holes:

> If the first and last support runs each have at least $h+1$ entries, and every gap has length at most $h$, then the factorization is fair.

Indeed, the last-fraction reflection argument makes the final $h+1$ coefficients equal one. A positive $b_j$, for $1\le j\le m$, would then force a block of $h+1$ consecutive holes. Near the upper endpoint, the unit coefficient at degree $j$ itself gives the contradiction.

The lengths of internal support runs are unrestricted. This removes a restriction in the explicit all-runs-length condition stated in the recent support-cut literature [3]; the exact relationship with the full recursive criterion, and novelty of the present formulation, have not been exhaustively classified.

### 3.2 Exhausting the three-hole patterns

The proof divides the possible hole patterns into:

1. At most two holes: an elementary proof in all degrees.
2. Three consecutive holes: two support runs, handled by an elementary truncation argument.
3. Three isolated holes: an elementary degree-independent reduction for degrees at least twelve; an exact finite closure for the smaller range; five explicit exceptional shapes.
4. One adjacent pair and a separated hole: an elementary all-degree treatment away from the endpoints, and a separate endpoint analysis with a small exact finite list.

For the isolated-hole finite range, 126 supports are considered: 116 close by unit propagation, and the remaining ten belong to five reversal classes, each proved explicitly. The boundary finite check covers thirty supports.

The single support $\{0,2,5\}$, arising in degree five, uses Ghidelli's established 2022 theorem [4]. Thus the three-hole result does not depend on accepting an unaudited new general trinomial claim.

The argument also respects division by a common exponent divisor. If $A(X)=F(X^d)$, the cofactor residue-zero slice $H(Y)=\sum_j b_{dj}Y^j$ satisfies $FH\in\{0,1\}[Y]$. It is monic because $F$ is monic and the nonzero leading product coefficient is one. Apply the support theorem to $F,H$.

Consequently, every hypothetical counterexample must have **at least four holes in each factor's support on its own primitive exponent lattice**.

## 4. An exact obstruction to the spectral relaxation

The following construction is a rigorous negative result about a stronger proposed statement. It is not an unfair factorization.

Let $t$ be the unique root in $(199/1000,1/5)$ of
$$
t^8+36t^6+70t^4-28t^2+1=0,
$$
and put
$$
v=\frac{1+t^2}{2},\qquad
h=\frac{t^4-6t^2+1}{8t}.
$$
Take
$$
C=(1+X)(1+X^2+X^4+X^8).
$$
The coefficients of $Q$, in ascending order, are
$$
\begin{aligned}
(&1,\ 1+t,\ t+v,\ v+h,\ 1-t^2+h,\\
 &1-t^2-h,\ v-h,\ v-t,\ 1-t,\ 1).
\end{aligned}
$$
All ten coefficients are strictly positive, and
$$
QQ^*=CC^*,\qquad Q(1)=C(1)=8,\qquad
\sum_jq_j^2=8.
$$
Nevertheless $q_1=1+t>1$, so $Q$ is not Boolean.

For an exact factorization certificate, set
$$
\alpha=\frac{t+t^{-1}}2,\quad
\gamma=\frac{t^{-1}-t}2,\quad
\beta=\frac{\alpha^2}{2},\quad
H=X^4+\alpha X^3+\beta X^2+\gamma X+1.
$$
The defining equation for $t$ gives
$$
H(X)H(-X)=1+X^2+X^4+X^8,\qquad
Q=(1+X)H^*(X)H(-X).
$$
This proves the reciprocal identity. Since $Q$ is monic and divides $CC^*$, its coefficients are algebraic integers.

The interval for $t$ proves positivity without numerical tolerances. The checker verifies the polynomial identities by exact remainders, the isolating inequalities, and irreducibility of the degree-eight field polynomial.

The original second factor $(1+X)H(-X)$ has coefficient $1-\gamma<0$ at $X$. Thus the construction fails exactly the required nonnegativity of both original factors.

The implication for our research is decisive: the full reciprocal identity, positive algebraic-integer twin coefficients, and endpoint normalization do not force Booleanity. A successful general proof must use a condition that distinguishes actual positive factorizations from this example.

## 5. What survives from the field-extension idea

The paper that motivated the question [5] constructs nonzero algebraic integers from normalized determinants. Their value decays like $\exp(-cK^3)$ at the distinguished embedding, while the other conjugates grow only like $\exp(O(K^2\log^3K))$. A positive integer norm cannot tend to zero. Its Pisot/Salem hypothesis controls the other conjugates of the base.

That mechanism is relevant to dice, but the required control is not automatic. The four-term proof uses the simpler consequence of integrality that a fractional $a$ has an expanding conjugate, and then uses positivity and Fourier bounds to contradict its growth.

For the unrestricted twin, one can strengthen the existing embedding-energy inequality. Let $K$ contain its coefficients, with signature $(r,s)$ and degree $d=r+2s>1$. For each complex pair choose an embedding $\sigma$, and write
$$
E_\sigma=\sum_j|\sigma(q_j)|^2.
$$
Norm integrality and Hölder give
$$
\prod_{\text{complex pairs}}E_\sigma^2
\ge
N^{-(r-1)}
\left(\sum_{q_j>0}q_j^{-2/(d-1)}\right)^{d-1}.
$$
Using $\sum q_j=N$ in Jensen's inequality yields
$$
\boxed{\displaystyle
\prod_{\text{complex pairs}}(E_\sigma/N)^2
\ge (M/N)^{d+1}.}
$$
This improves the previous exponent $d$ to $d+1$.

For a complex cubic field,
$$
E_\sigma\ge\sum_{q_j>0}\frac1{q_j}
\ge\frac{M^2}{N}>N
$$
in a hypothetical unfair case. A totally real coefficient field is excluded immediately. For complex fields, the missing ingredient is a suitable upper bound, derived from genuine factor positivity.

Carry-free tensor powers do not manufacture such an upper bound. They raise $M,N,E_\sigma$, and the inverse-power sum to corresponding powers. The inequalities reproduce themselves exactly.

## 6. Galois restrictions and recent literature

The arithmetic note in the archive proves an additional exclusion criterion. Factor $C$ over $\mathbb Q$ into noncyclotomic irreducibles and cyclotomic factors. If the augmentation representations on the noncyclotomic root blocks are irreducible and pairwise nonisomorphic, every nonnegative monic factorization is fair.

The reason is that the root-selection vector of a constant-one factor is a multiplicative relation modulo roots of unity. Irreducibility and multiplicity-freeness force that vector to be constant on each noncyclotomic root block. The remaining unit-circle pieces are self-reciprocal, making the twin rational.

A concrete corollary is fairness when the distinct noncyclotomic irreducible factors have distinct prime degrees, allowing repeated occurrences of each factor. The root-relation ingredients are classical; no novelty is claimed for them.

The literature check identified the following useful inputs and limits:

| Work | Relevance to this attempt | What it does not supply |
|---|---|---|
| Baravelli, November 20, 2026 [1] | All trinomial factors; directly useful strip/Fourier mechanism | A theorem for arbitrary sparse factors |
| Hasanbegović, November 2026 [2], and Yu, December 2026 [3] | Symmetric-support and recursive support-cut arguments | A classification of all supports |
| Alsalem, December 2, 2026 [6] | Strong and inverse Littlewood statements; a potential way to exploit unusually small Fourier norm | The required small-norm hypothesis for a hypothetical unfair product |
| Gowers–Green–Manners–Tao [7] | Polynomial structural bounds for small doubling in bounded-torsion groups | A small-doubling reduction for arbitrary dice supports |
| Combot, Math. Comp. 2026 [8] | Polynomial-time computation of additive and multiplicative relations among polynomial roots | A polynomial-time solution of the subsequent bounded root-selection and positivity problem |
| Breuillard–Varjú [9] | Under the appropriate Dedekind-RH hypothesis, random Boolean polynomials have a cyclotomic part and a large irreducible factor with highly transitive Galois group | A deterministic theorem covering the exceptional cases |

The random-polynomial theorem and the Galois criterion combine to give a conditional estimate
$$
\Pr(C_D\text{ has an unfair factorization})
\le \exp\!\left(-c\sqrt D/(\log D)^2\right)
$$
for random Boolean coefficients with constant and leading coefficients one. The RH hypothesis remains. The detailed derivation is in the arithmetic note.

For Baravelli's result, the mathematical argument and actual Lean proof-import chain were inspected. The relevant solution sources had no proof placeholders in that chain; the separate challenge declarations were not imported. The subsequent [repository audit](../../AUDIT.md) includes a fresh build and a successful Lean kernel comparison. The Littlewood paper's statements and hypotheses were checked for applicability; its full proof was not independently audited here.

## 7. Numerical experiments and remaining scope

The fourth-degree localized moment relaxation was tested at factor degrees $7$ and $13$. One computation added exact-form positive-semidefinite inequalities through numerical cutting planes; another used a semidefinite solver, including a second formulation with exact linear identities removed.

These computations did not produce a rigorous feasible witness or an infeasibility certificate. Small residual violations are not a counterexample. Their status remains inconclusive, and no theorem in this report relies on those floating-point outputs.

The complete four-term proof is materially different: numerical exploration suggested which inequalities to test, but every accepted region in its final certificates is justified by exact integer or rational arithmetic.

The most concrete continuation is to extend the strip argument to longer Boolean blocks plus one fractional term. A structural lemma for $1+y+\cdots+y^{q-1}$ is included in the archive: it proves $a<1/q$ and forces the first $3q$ product rows on every strip. No general Fourier-and-counting closure for all such blocks is claimed.

For the unrestricted conjecture, the central missing statement is still one that uses both nonnegative factors strongly enough to force the reciprocal twin to be Boolean, rational, or totally real, or to provide an equivalent overlap bound. The spectral example above shows why omitting that factor-level information is fatal to several tempting stronger formulations.

A concrete arithmetic target is a finite bound depending only on the coefficient field:
$$
\sum_i a_i b_i\le F(K)<\infty
$$
for all admissible factorizations with coefficients in a fixed number field $K$, with no degree dependence. A carry-free $t$-fold tensor keeps the field inside $K$ and raises the overlap to its $t$-th power. The bound would therefore force the original overlap to be at most one, proving fairness. No such bound was obtained. The archive's global-obstruction note explains why elementary norm arguments, spectral identities, and tensorization alone do not establish it.

## References

1. Alessandro Baravelli, [The unfair 0–1 polynomial conjecture for trinomial factors, v2](https://hexagonmath.org/2611.00674v2), 20 November 2026. [Proof repository](https://github.com/esonde/unfair-polynomials-conjecture).
2. Emina Hasanbegović, [Structural Results on the Unfair 0–1 Polynomial Conjecture](https://arxiv.org/abs/2611.14596), November 2026.
3. Yi Yu, [The unfair 0–1 polynomial conjecture: an iterated support-cut criterion](https://zenodo.org/records/24808869), December 2026. The primary PDF was inspected.
4. Luca Ghidelli, [Progress on the unfair 0–1-polynomials conjecture using linear recurrences and numerical analysis](https://arxiv.org/abs/2209.09843), 2022, Theorem 1.2.
5. twinheterodox, [A signed sum of reciprocal Fibonacci squares](https://hexagonmath.org/2612.00644v1), December 2026. [Manuscript source](https://github.com/twinheterodox/signed-fibonacci-squares/blob/main/paper/signed-fibonacci-squares.tex).
6. Abdulaziz E. Alsalem, [A Proof of the Inverse and Strong Littlewood Conjectures](https://arxiv.org/abs/2612.03970), 2 December 2026.
7. W. T. Gowers, Ben Green, Freddie Manners, Terence Tao, [Marton's Conjecture in abelian groups with bounded torsion](https://arxiv.org/abs/2404.02244), 2024.
8. Thierry Combot, [Computing linear relations between polynomial roots](https://doi.org/10.1090/mcom/4081), Mathematics of Computation 95 (2026), 999–1022; electronically published 11 March 2025.
9. Emmanuel Breuillard and Peter P. Varjú, [Irreducibility of random polynomials of large degree](https://arxiv.org/abs/1810.13360), Acta Mathematica 223 (2019), 195–249, Theorem 2.
