# What remains missing in the unrestricted conjecture

This is a critical synthesis of the arithmetic route after the 7 December 2026 sprint. No argument below establishes the unrestricted conjecture.

## 1. The exact overlap target

Normalize A(0)=B(0)=1, put n=deg B, and Q=A B*. Its degree-n coefficient is

    q_n=sum_i a_i b_i=1+sum_{i>0} a_i b_i.

The conjecture is equivalent to q_n=1. If q_n=1, all same-index positive overlaps vanish. Inducting in c_k=a_k+b_k+sum_{0<i<k}a_i b_{k-i} then forces both factors Boolean. Conversely, Boolean factors with Boolean product cannot share any positive support index.

Thus an adequate missing lemma is the degree-independent bound

    sum_i a_i b_i <= 1

under the full factor-positivity hypotheses. It is not justified by the weaker spectral identity QQ*=CC* and Q>=0: the exact degree-nine spectral obstruction constructed in arithmetic_and_galois.md disproves that relaxation.

## 2. Even a finite bound depending only on the coefficient field would suffice

Let K contain the coefficients of a putative factorization. For a carry-free tensor power, the coefficient field stays K and the overlap becomes q_n^k. Hence a theorem of the form

    sum_i a_i b_i <= F(K)<infinity

for every admissible factorization with coefficients in K, with no degree dependence, would prove the entire conjecture. Any universal finite bound would also suffice. This is a substantially weaker-looking estimate than the sharp bound one, but tensoring makes it logically equivalent in strength for this problem.

No such bound was obtained. Algebraic integers in a fixed nontotally-real field may have arbitrarily large conjugates while remaining inside [0,1] at its distinguished real place, so elementary lattice discreteness or Northcott finiteness does not provide it.

## 3. Why tensor powers do not improve the embedding inequality by themselves

For every embedding sigma of the coefficient field of Q,

    E_sigma=sum_j |sigma(q_j)|^2 >= |sum_j sigma(q_j)^2|=N.

Since q_0=1, equality holds exactly when all sigma(q_j) are real: equality in the triangle inequality requires all squared coefficient phases to agree with the positive phase of q_0^2.

Under a k-fold carry-free tensor,

    E_sigma(Q_k)=E_sigma(Q)^k,  N_k=N^k,
    M_k=M^k,  sum (q_j^{(k)})^{-alpha}=(sum q_j^{-alpha})^k.

Consequently the sharp arithmetic lower bounds simply raise to the k-th power. A proposed upper bound E_sigma(Q_k)<=N_k exp(o(k)) would already force E_sigma(Q)<=N, hence equality and realness at every embedding. That makes Q's coefficient field totally real; the established norm argument then proves fairness. Such an upper bound is therefore a reformulation of the main missing rigidity, not an automatic consequence of amplification.

The exact spectral obstruction has N=8, M=10, field signature (4,2), and complex embedding energies about 51 and 7042. Any proof of the requisite upper control must use positivity of both underlying factors A and B in a way that is absent from QQ*=CC* alone.

## 4. Carry-free factorization is itself a product problem

There is a stronger structural reason for caution. Let D=deg C and choose an integer base L>2D. Form

    C_k(x)=product_{j=0}^{k-1} C(x^{L^j}).

Suppose C_k=UV is a monic nonnegative factorization. Constants are one, and positivity implies supp U,supp V are subsets of supp C_k. Thus every exponent in either factor has base-L digits between zero and D. Sums of such digits are at most 2D<L, so multiplication has no carries. Replacing each digit position by an independent variable gives an exact multivariate factorization

    U_tilde(z_0,...,z_{k-1}) V_tilde(z_0,...,z_{k-1})
       = product_j C(z_j).

Unique factorization over R forces U_tilde and V_tilde to be products of one-variable factors, one for each coordinate. Normalize each such factor's constant coefficient to one. Coefficient positivity of the multivariate product then implies coefficient positivity of each one-variable factor, by looking at monomials supported on a single coordinate. Their leading coefficients are also one: each is at most one by the constant-one Boolean factorization, and the paired leading coefficients multiply to one.

Thus every positive factorization of C_k decomposes into positive factorizations of C itself. In particular, C_k is fair if and only if C is fair. Tensoring is useful for converting a degree-independent bound into rigidity, but it does not add an independent algebraic constraint.

## 5. The root-selection version of the missing step

The reciprocal-relation criterion in arithmetic_and_galois.md proves fairness when the only multiplicative root relations, modulo torsion, arise from rational irreducible blocks and reciprocal pairs. This is exact and computationally testable using modern root-relation algorithms.

Those relation spaces are not universally so simple: composed Boolean polynomials already have additional root-of-unity relations. Positivity sometimes eliminates the extra selections immediately, because supp A and supp B must lie inside supp C. For instance if C=C_0(x^g), both positive factors are polynomials in x^g.

A complete proof along this route would need to show that every root-selection vector compatible with *both* factor supports and coefficient positivity has Galois-invariant antisymmetric part under alpha->alpha^{-1}. This makes Q rational, and hence Boolean. We do not have that assertion for arbitrary relation modules, and none of the recent papers inspected supplies it.

## 6. What the support results actually add

True factor positivity gives unit anchors: a unit coefficient a_u=1 forces b_{u-s}=0 whenever a_s>0 and s<u. The three-hole theorem and bounded-gap/end-run theorem use precisely these implications, together with reflection of the first and last fractional coefficients. They do not follow from the spectral relaxation.

The remaining unrestricted step is to obtain an analogue of these anchors, or a uniform arithmetic bound, for arbitrary sparse patterns whose possible fractional indices survive every such propagation. The completed sparse G3 family and the at-most-three-hole theorem settle substantial families on opposite sides of this gap, but neither eliminates all such patterns.
