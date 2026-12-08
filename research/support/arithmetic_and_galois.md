# Arithmetic and Galois notes for the unfair dice sprint

Research date: 2026-12-07. These are audited partial results, not a proof of the general conjecture. The Galois ingredients are classical; the formulation for this project and the sharpened energy bound are derived here. Novelty has not been established.

## 1. Normalization and the reciprocal twin

Let A,B be monic polynomials with nonnegative real coefficients, and let C=AB have coefficients in {0,1}. Divide out initial powers of x, so C(0)=1. Since the coefficient of x^{deg B} in C is at least A(0), and conversely, A(0),B(0) <=1. Their product is 1, so both equal 1. Every coefficient of A and B is in [0,1]. Their coefficients are algebraic integers, since they are symmetric functions of selected roots of monic integer C.

Put m=deg A, n=deg B, D=m+n, and F*(x)=x^{deg F}F(1/x). Set Q=A B*=sum q_j x^j and N=C(1). Then

    Q Q* = C C*,       sum_j q_j = sum_j q_j^2 = N.

All q_j are nonnegative algebraic integers. The equality of squared norms comes from the middle coefficient of QQ*=CC*. Let M be the number of nonzero q_j. Cauchy gives M>=N, with equality precisely when every nonzero q_j=1.

The implication Q Boolean => A,B Boolean is elementary but necessary: q_n=sum_i a_i b_i >=a_0b_0=1. If Q is Boolean, q_n=1, hence a_i b_i=0 for every i>0. Induct on k in c_k=a_k+b_k+sum_{0<i<k}a_i b_{k-i}. Earlier coefficients are Boolean; the remaining sum a_k+b_k is an integer in {0,1}, and at most one of a_k,b_k is positive. Thus both are Boolean. Therefore an unfair factorization has M>N.

An equally useful consequence is:

**Rational-twin criterion.** If Q has rational coefficients, the factorization is fair. Indeed q_j are nonnegative integers and sum q_j(q_j-1)=0, so every q_j is 0 or 1, and the preceding argument applies.

## 2. Sharpened embedding-energy inequality

Let K be any number field containing the coefficients of Q, with chosen real embedding giving the displayed positive q_j. Write signature (r,s), d=r+2s. For an embedding sigma set E_sigma=sum_j |sigma(q_j)|^2. At every real embedding E_sigma=N, because sum q_j^2=N is algebraic.

For d>1, integrality of every nonzero q_j gives

    product_{sigma != id} |sigma(q_j)|^2 >= q_j^{-2}.

Sum the (d-1)-st roots and use Holder over the d-1 other embeddings:

    (sum_{q_j>0} q_j^{-2/(d-1)})^{d-1}
       <= product_{sigma != id} E_sigma
       = N^{r-1} product_{complex pairs} E_sigma^2.

Thus the precise bound is

    product_{complex pairs} E_sigma^2
       >= N^{-(r-1)} (sum q_j^{-2/(d-1)})^{d-1}.      (2.1)

Jensen, using sum q_j=N rather than sum q_j^2=N, gives

    sum q_j^{-2/(d-1)} >= M (M/N)^{2/(d-1)},

and consequently

    product_{complex pairs} (E_sigma/N)^2 >= (M/N)^{d+1}.  (2.2)

This improves the previously proposed exponent d to d+1. When M>N, Jensen is strict, since the positive q_j cannot all be equal while both sums equal N.

For a complex cubic field (r,s)=(1,1), (2.1) becomes particularly transparent:

    E_sigma >= sum_{q_j>0} 1/q_j >= M^2/N > N.

When s=0, (2.2) contradicts M>N, recovering totally-real exclusion. Equivalently, the earlier support/norm proof may be used. No argument here bounds E_sigma from above in complex embeddings.

**Tensor limitation.** Under a carry-free tensor power, N -> N^k, M -> M^k, E_sigma -> E_sigma^k, and the inverse-power sum in (2.1) is likewise raised to its k-th power. Every displayed inequality simply raises to the k-th power. Tensoring by itself cannot close the missing upper bound or strengthen its base.

## 3. Root-selection formulation

For a monic constant-one factor A of C, its root multiplicity vector e satisfies

    product_alpha (-alpha)^{e_alpha}=1.

It is fixed by ordinary complex conjugation and obeys 0<=e_alpha<=multiplicity_C(alpha). This converts an unfair candidate into a bounded integer-vector problem inside the multiplicative relation lattice, followed by exact coefficient sign tests.

Use relations modulo roots of unity to obtain a rational vector space R: a rational vector v belongs to R if, after clearing its denominators, product alpha^{k v_alpha} is a root of unity. R is stable under the Galois group. Every complete irreducible root-block vector lies in R, because each monic irreducible integer factor of C has constant term 1. (Its constant term is an integer unit; no positive real root and its positive leading term force positive sign.)

## 4. Irreducible augmentation criterion

Let f be an irreducible noncyclotomic factor with n roots. Suppose the augmentation representation W={v in Q^n:sum v_i=0} is irreducible for its Galois root action. Then the only torsion multiplicative relations supported on this root set are constant vectors.

Proof: R contains Q*1. A nonconstant relation has a nonzero augmentation component; irreducibility would force all W into R. Then R=Q^n, so each root is torsion, contrary to f noncyclotomic.

This applies when the root action is doubly transitive. It also applies for every prime degree p: a transitive group of degree p contains a p-cycle, and its augmentation representation over Q is irreducible because Phi_p is irreducible. Thus every irreducible Boolean polynomial of prime degree is fair. The underlying multiplicative-relation fact is classical (Drmota--Skalba, Dixon); no novelty is claimed for that ingredient.

## 5. Reducible multiplicity-free criterion

Factor C over Q into its distinct noncyclotomic irreducibles f_1,...,f_t, with arbitrary positive multiplicities, and a cyclotomic factor. Let G be the global splitting-field Galois group. Let W_i be the augmentation Q[G]-module on the roots of f_i.

**Theorem.** If every W_i is irreducible and the W_i are pairwise nonisomorphic, then every nonnegative monic factorization C=AB is fair.

Proof. On the noncyclotomic roots write the permutation space as U direct-sum W_1 direct-sum ... direct-sum W_t, where U is the span of complete block indicators. The torsion relation kernel R is G-stable and contains U. Maschke semisimplicity and the multiplicity-free nontrivial summands imply R=U direct-sum (some W_i). Containing any W_i would force all roots of f_i to be torsion, as above. Hence R=U.

For a constant-one factor A, discard its cyclotomic roots from its root-product relation; their product is torsion, so its remaining exponent vector is in R. It is constant on each f_i-block, giving a rational integer factor A_nc. The residual A_c has only roots of unity and is real (since A and A_nc are real). Its coefficients lie in a totally real cyclotomic field. The same holds for B, so totally-real exclusion applies.

Alternatively, A_c*=A_c and B_c*=B_c because they are real with roots on the unit circle and constant term 1. Therefore Q=A_nc B_nc* A_c B_c is rational. Apply the rational-twin criterion. This alternative does not need the embedding-energy theorem.

Concrete corollaries:

- C is fair if its noncyclotomic irreducible factors all have distinct prime degrees.
- More generally, distinct degrees suffice when all the augmentation representations are irreducible.
- Even equal degrees are allowed if the relevant representations are nonisomorphic. Distinct splitting fields are a sufficient condition for this once augmentation irreducibility holds: the standard permutation representation is faithful, so different splitting fields give different kernels in G.

These statements allow repeated occurrences of a given irreducible factor; its multiplicity changes only the bounded integer range for its common selected root multiplicity.

## 6. A still broader criterion allowing reciprocal relations

Let Omega be the noncyclotomic roots of CC*, without multiplicity. Inversion iota:alpha->alpha^{-1} commutes with G. Let V=Q^Omega, U=V^G, and V^+={v:iota(v)=v}. All complete rational root-block indicators and reciprocal-pair indicators are torsion relations, so U+V^+ is contained in R.

**Reciprocal-relation criterion.** If R=U+V^+, then C is fair.

Proof. For a factor root-selection vector e, its noncyclotomic part belongs to R, so (1-iota)e is G-invariant. The root multiplicities of Q=A B* are

    qroot(alpha)=multiplicity_C(alpha^{-1})+e(alpha)-e(alpha^{-1}).

These are G-invariant outside the unit roots. On unit roots, realness of A identifies reciprocal roots with conjugate roots, so e(alpha)=e(alpha^{-1}); therefore the same expression is G-invariant there too. Thus Q is rational, and the rational-twin criterion proves fairness.

This handles irrational self-reciprocal pieces; it is more flexible than demanding A itself rational. It expresses a plausible exact computational obstruction: unexpected relations modulo norms and reciprocal pairing are necessary for unfairness.

## 7. Limitations of the lattice route

Multiplicative root relations alone are insufficient to close all cases. For example, C=x^33+x^11+1 admits nonrational real monic cubic divisors with constant term 1 and positive coefficients below 1. Let rho be the real root in (0,1) of rho^3+rho-1=0, let beta be the upper-half-plane root of z^3+z+1, and theta=(arg beta+4*pi)/11. Choose roots

    -rho^(1/11), rho^(-1/22) exp(i theta), rho^(-1/22) exp(-i theta).

They are roots of C and their product is -1. The cubic has coefficients

    A=x^3+a x^2+b x+1,
    a=rho^(1/11)-2 rho^(-1/22) cos theta,
    b=rho^(-1/11)-2 rho^(1/22) cos theta.

To bound both coefficients, write $s=\rho^{1/11}$. Evaluation of the cubic at $2/3$ and 1 gives $19/20<s<1$. Since $\Re\beta=\rho/2>0$, we have $4\pi/11<\theta<9\pi/22$, so $1/4<\cos\theta<3/7$ by bounding $\sin(\pi/2-\theta)$ between $u-u^3/6$ and $u$ at $u=\pi/2-\theta$. Substitution gives $0<a,b<1$. A monic rational divisor would have integer coefficients by Gauss's lemma, so the divisor is irrational. This does not refute the conjecture: C/A has negative coefficients. In this example positivity excludes the divisor immediately because supp A is not contained in supp C. More generally, if C=C_0(x^k), positivity forces both A,B to be polynomials in x^k. Composition-generated root relations therefore require a support reduction, not just a field argument.

No complete proof of the conjecture, and no proof covering every complex cubic coefficient field, was found in this arithmetic branch.

## 7A. Exact positive spectral obstruction (stronger than moment examples)

The full reciprocal identity with positive coefficients is insufficient to prove unfair-dice rigidity. The following is an exact counterexample to that proposed stronger statement, NOT to unfair dice.

Let t be the unique root in (199/1000,1/5) of

    f(t)=t^8+36t^6+70t^4-28t^2+1.

Set v=(1+t^2)/2 and h=(t^4-6t^2+1)/(8t). Let

    C=(1+x)(1+x^2+x^4+x^8),

and let Q have coefficient list (constant coefficient first)

    [1, 1+t, t+v, v+h, 1-t^2+h,
     1-t^2-h, v-h, v-t, 1-t, 1].

Then C is Boolean with C(1)=8, all ten coefficients of Q are strictly positive, q_0=q_9=1, q_1=1+t>1, and QQ*=CC*. Consequently sum q_j=sum q_j^2=8 but M=10>8.

Exact certificate: put

    a=(t+t^{-1})/2, c=(t^{-1}-t)/2, b=a^2/2,
    H=x^4+a x^3+b x^2+c x+1.

The equation f(t)=0 gives H(x)H(-x)=1+x^2+x^4+x^8 and

    Q=(1+x) H*(x) H(-x).

Therefore QQ*=CC* by direct multiplication. Q is monic and its roots belong to CC*, so its coefficients are algebraic integers, even though the displayed formulas use denominators.

The isolating interval is certified by

    f(199/1000)=3186941705748389118401 / 10^24 >0,
    f(1/5)=-2224/390625 <0,

and f'<0 throughout that interval. Also h>0 and h'<0 there, with h(199/1000)<1/2. Hence v>1/2>h, while 1-t^2>24/25>h. These inequalities establish positivity of every listed coefficient without numerical tolerance. The other entries are immediate; v-t=(1-t)^2/2.

The polynomial f is irreducible over Q. Its factor degrees modulo 3 are 4+4, namely (t^4+t-1)(t^4-t-1), with both quartics irreducible. Modulo 11 its factor degrees are 2+6, namely (t^2+3)(t^6+4t^2+4), with both factors irreducible. A proper rational factor would have to have degree 4 by the first factorization, and degree 2 or 6 by the second, impossible. Since q_1=1+t, the coefficient field is exactly Q(t), degree 8. The quartic in u=t^2 has two positive and two negative real roots, so the field signature is (4,2), not (1,1).

For orientation, t≈0.199359144867721 and the q-list is approximately

    [1,1.1993591449,.7192311792,.9983522036,1.4387361007,
     .4817757620,.0413918650,.3205128895,.8006408551,1].

The complex embedding energies are about 51.2571 and 7041.5542 (while every real embedding has energy 8). These numbers are illustrations, not part of the certificate.

Why this is not a dice counterexample: C=H(x)[(1+x)H(-x)], but the second factor has x-coefficient 1-c<0 (c≈2.40836). Positivity of both underlying factors is precisely the ingredient absent from the spectral relaxation.

The exact symbolic checker is `verify_spectral_obstruction.py` in this directory. Its essential assertions are polynomial remainders modulo f, finite-field irreducibility, and rational inequalities.

## 8. Relevant sources

- Luca Ghidelli, Progress on the unfair 0-1-polynomials conjecture using linear recurrences and numerical analysis, arXiv:2209.09843. Primary PDF https://arxiv.org/pdf/2209.09843.
- John D. Dixon, Polynomials with nontrivial relations between their roots, Acta Arithmetica 82 (1997), 293--302. DOI 10.4064/aa-82-3-293-302. Primary PDF https://matwbn.icm.edu.pl/ksiazki/aa/aa82/aa8236.pdf.
- Tao Zheng, Characterizing Triviality of the Exponent Lattice of A Polynomial through Galois and Galois-Like Groups, arXiv:2005.01963, CASC 2020. https://arxiv.org/abs/2005.01963.
- Thierry Combot, Computing linear relations between polynomial roots, Math. Comp. 95 (2026), 999--1022, online March 11, 2025. DOI 10.1090/mcom/4081. Theorem 1 supplies polynomial-time algorithms in degree and coefficient height for additive and multiplicative root relations. The stated theoretical bound is soft-O(n^24+n^21 h^3), with a smaller practical cost discussed. Author-uploaded full text: https://www.researchgate.net/publication/389769045_Computing_linear_relations_between_polynomial_roots. Official publication page: https://doi.org/10.1090/mcom/4081. This makes the root-lattice obstruction concrete and computable, but the subsequent bounded integer-vector search can still be combinatorial; do not claim an overall polynomial-time unfair-dice decision algorithm.

## 9. Conditional generic-case consequence

Let C_D=x^D+epsilon_{D-1}x^{D-1}+...+epsilon_1 x+1, with independent unbiased Boolean epsilon_i. The deterministic endpoints are allowed because only the interior coefficients must have a common law, whose squared probability masses sum to 1/2. Take tau=1/4. Assuming RH for the Dedekind zeta functions of Q and the fields generated by arbitrary subsets of roots of such polynomials, Breuillard--Varju Theorem 2 implies, outside probability exp(-c sqrt(D)/(log D)^2), a factorization

    C_D=Phi P,

where Phi is cyclotomic, P is irreducible of degree D-O(sqrt(D)), and Gal(P) contains the alternating group. For all sufficiently large D, the augmentation representation on roots of P is irreducible. Section 5 (one noncyclotomic factor) applies, even if Phi is nontrivial. Consequently

    Pr(C_D admits an unfair factorization)
       <= exp(-c' sqrt(D)/(log D)^2).

This is an application of an established conditional random-polynomial theorem; no novelty or unconditional claim is made. The sharper point is that cyclotomic factors do not force us to weaken this estimate to the much larger probability that C_D is reducible.

Source: Emmanuel Breuillard and Peter P. Varju, Irreducibility of random polynomials of large degree, Acta Math. 223 (2019), 195--249, arXiv:1810.13360, Theorem 2. Primary PDF https://arxiv.org/pdf/1810.13360; abstract https://arxiv.org/abs/1810.13360.
