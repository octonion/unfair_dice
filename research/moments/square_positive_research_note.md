# Unfair dice: square-positive obstructions and a conditioned-positivity lift

Research checkpoint: 14 October 2026.

## Scope and status

The target is the unrestricted unfair 0–1 polynomial conjecture, not a trinomial family. This note does not prove or disprove that conjecture. It proves an all-degree obstruction to one proposed relaxation by combining an exact rational pseudomoment witness with a tensor-closure argument. It also proves an exact reformulation of the stronger, fully weighted degree-four positivity conditions using square-root variables on circles.

The pseudomoment is not a polynomial factorization and is not a probability distribution on admissible factors. Its bare moment matrix is positive semidefinite, but a specifically identified weighted square has negative expectation. All sign claims about the supplied witness are verified by a separate standard-library Python verifier using integers and rational numbers.

## 1. Actual overlap and the tensor criterion

Write A(x)=sum a_i x^i, B(x)=sum b_j x^j and AB=C, where A,B are monic and nonnegative and C is Boolean. After removing initial powers of x, a_0=a_m=b_0=b_n=1 and every coefficient lies in [0,1]. Define I=sum_i a_i b_i after zero padding.

Then I>=1, and I=1 if and only if both factors are Boolean. Indeed, I=1 forces a_i b_i=0 for all i>0. Induction in c_k=a_k+b_k+sum_{0<i<k}a_i b_{k-i} then makes both new coefficients Boolean.

For M>m+n, the carry-free products A_N=product_{t=0}^{N-1} A(x^{M^t}) and B_N=product_{t=0}^{N-1} B(x^{M^t}) are again admissible, with I_N=I^N. Their total degree grows exponentially with N. Hence any uniform bound I<=D^{o(1)} for actual factors proves the full conjecture.

This criterion remains valid. The new result concerns the strength of a proposed method for proving the bound, not the criterion itself.

## 2. Precisely specified relaxation G_4

Let v denote the interior coefficient variables, fix the four endpoint coefficients at 1, and put c_k=sum_{i+j=k}a_i b_j. A box literal is v_i or 1-v_i. A functional Lambda on polynomials of total degree at most four belongs to G_4(m,n) if:

1. Lambda(1)=1.
2. Lambda(w)>=0 for every product w of at most four box literals, with repetitions allowed.
3. Lambda((1-c_k)w)>=0 for every product w of at most two box literals.
4. Lambda(c_k^2-c_k)=0 for every k.
5. Lambda(q^2)>=0 for every polynomial q of degree at most two.

The fifth condition is positive semidefiniteness of M_2(Lambda), the Gram matrix indexed by monomials of degree at most two. This is bare square positivity. It is NOT the full truncated preordering on the coefficient box: for example, it does not require Lambda(v_i v_j q^2)>=0 for linear q.

Every genuine admissible factorization induces a member by evaluation. The first four conditions are the previously studied H_4. Saturation Lambda(a_i b_j(1-c_{i+j}))=0 follows by summing nonnegative cap terms. The finite witness below also satisfies all allowable degree-four monomial localizations of the output and saturation equations, and endpoint zero equations. Tensor closure is asserted for G_4 as defined here, not automatically for every additional localized equality.

## 3. Exact square-positive witness

**Computer-assisted lemma.** There is a rational Lambda in G_4(7,13) with Lambda(I)=6/5.

The independent verifier checks:

- 3,424 retained moments through total degree four;
- 1,255 equalities including normalization;
- 52,637 scalar nonnegativity inequalities;
- a 143 by 143 reduced bare moment matrix of exact rank 139;
- an exact overlap of 6/5.

The common denominator has 45 bits. Forced zero coefficients b_6=b_7=0 and monomials forced zero by c_7=c_13=1 are eliminated; the functional on the original variables is recovered by substituting these zeros. The reduced variable list is

    a1,a2,a3,a4,a5,a6,b1,b2,b3,b4,b5,b8,b9,b10,b11,b12.

### Exact PSD proof

Four kernel polynomials are

    a1-a1^2-a1*b1,
    b1-b1^2-a1*b1,
    a6-a6^2-a6*b12,
    b12-b12^2-a6*b12.

The verifier checks that these annihilate the entire Gram matrix. Remove the coordinates a1^2,b1^2,a6^2,b12^2. The remaining principal matrix H has size 139. After clearing the common positive denominator, the supplied integer matrix R satisfies strict symmetric diagonal dominance of R H R^T with positive diagonal. The smallest diagonal-minus-off-diagonal-absolute-row-sum is

    25353011069134807052197270913024.

Thus R H R^T is positive definite. It follows that R is nonsingular and H is positive definite. The independent kernel vectors complement these principal coordinates, so the full reduced Gram matrix is positive semidefinite of rank 139. No floating-point eigenvalue test is used in the verifier. The degree-one principal Gram matrix is positive definite of rank 17, so the witness is not flat: ranks 17 and 139 differ.

### A weighted square fails exactly

The same witness satisfies

    Lambda(a1*b1*(a1-b1)^2)
      = -204611021303/4398046511104 < 0.

For comparison,

    Lambda(a1*b1) = 204963850809/4398046511104 > 0,
    Lambda((a1-b1)^2) = 50201224237/549755813888 > 0.

Thus the new witness passes the ordinary square that rejected the old witness, but fails its coefficient-product-weighted version. It cannot be a measure supported on nonnegative coefficients.

The discovery stage used numerical feasibility followed by exact rational reconstruction. The proof stage independently regenerates the constraints and checks the rational data, including the exact PSD congruence certificate.

## 4. Tensor amplification with bare Gram positivity

**Theorem.** If Lambda belongs to G_4(m,n), then for every N and M>m+n there exists Lambda_N in G_4(m S_N,n S_N), S_N=1+M+...+M^(N-1), with Lambda_N(I)=Lambda(I)^N.

**Proof.** Take N independent copies of the coefficient variables and of Lambda. If u has base-M digits u_t, substitute the new coefficient a'_u by product_t a_{u_t}^{(t)}, with zero for an out-of-range digit. Do the same for B. Every degree-four polynomial in the new variables pulls back to degree at most four in each block, so the tensor functional is defined.

No carries occur, hence c'_k=product_t c_{k_t}^{(t)}. Therefore Lambda_N((c'_k)^2)=product_t Lambda(c_{k_t}^2)=product_t Lambda(c_{k_t})=Lambda_N(c'_k).

Box positivity follows from

    1-product_t v_t = sum_t (1-v_t) product_{s<t}v_s.

Expanding products of at most four new literals gives positive sums of block products with at most four old literals per block. For caps use

    1-product_t c_t = sum_t (1-c_t) product_{s<t}c_s.

After expanding at most two accompanying literals, the distinguished block uses a cap inequality; earlier blocks use that each c_s is a sum of products of at most two coefficient variables, leaving room for two literals.

For bare square positivity, a quadratic q in the new variables pulls back to a polynomial of degree at most two in each block. Its squared norm is computed by the tensor-product Gram matrix M_2(Lambda)^{tensor N}, which is PSD. Finally the overlap sum separates across digit vectors. QED.

Taking the exact witness and M=21 yields

    D_N=21^N-1,
    Lambda_N(I)=(6/5)^N=(D_N+1)^[log(6/5)/log(21)].

The exponent is approximately 0.05988510859. Consequently neither an absolute bound nor a degree-subpolynomial bound for overlap holds on G_4. This is an all-degree obstruction, despite the finite seed certificate.

This theorem does not rule out the fully localized degree-four preordering, higher-order moment methods, structural branching, or arithmetic arguments.

## 5. Positivity after conditioning

For w=a_i b_j with Lambda(w)>0, define the truncated conditioned functional

    Lambda_w(f)=Lambda(w f)/Lambda(w).

A genuine nonnegative measure remains nonnegative after this reweighting. At degree four, positivity of all squares of linear polynomials after conditioning is precisely M_1(w Lambda)>=0.

For the witness,

    Lambda_(a1*b1)((a1-b1)^2)
      = -204611021303/204963850809 < 0.

Thus the failure is explicit lack of positive conditioning, not failure to check the unweighted Gram matrix.

A fully weighted degree-four relaxation P_4 is obtained by requiring

    Lambda(w q^2)>=0 whenever |w|+2 deg(q)<=4,
    Lambda((1-c_k)w q^2)>=0 whenever |w|+2 deg(q)<=2,

where w is a product of box literals and |w| counts its factors. Keep normalization and Boolean output equations. These constraints include the H_4 scalar conditions. Repeated literals are harmless and can be absorbed into squares when even powers occur.

The same tensor argument proves tensor closure of P_4: expand new literal weights blockwise, then use tensor products of the corresponding localizing Gram matrices. For cap weights use the cap telescoping identity and expand the preceding c factors into positive degree-two monomials. All per-block degree budgets are preserved.

Consequently an absolute bound on P_4 would already force its sharp bound Lambda(I)<=1. Conversely, one exact P_4 witness with overlap greater than one would rule out all constant/subpolynomial bounds in that relaxation by tensoring. No such P_4 witness or uniform bound is established here.

## 6. Exact circle lift of weighted quartic positivity

This reformulation applies in every number of coefficient variables.

For each v_i introduce s_i,t_i and impose

    v_i=s_i^2,  1-v_i=t_i^2,  s_i^2+t_i^2=1.

A weight w=product of box literals becomes a square:

    w(v)q(v)^2 = [ product literal-amplitudes * q(s_1^2,...,s_d^2) ]^2.

If |w|+2 deg(q)<=4, the polynomial inside brackets has degree at most four, so its square has amplitude degree at most eight.

**Lift theorem.** A degree-four functional Lambda satisfies the full weighted box positivity above if and only if it admits a degree-eight amplitude functional Gamma satisfying:

- Gamma(p(s^2))=Lambda(p(v)) for coefficient polynomials of degree at most four;
- Gamma(Q^2)>=0 for all amplitude polynomials Q of degree at most four;
- Gamma((s_i^2+t_i^2-1)H)=0 whenever deg(H)<=6.

Moreover, the weighted cap conditions are equivalent, in this lift, to

    Gamma((1-c_k(s^2))Q^2)>=0,  deg(Q)<=2.

One may choose Gamma invariant under independent sign changes of every s_i and t_i. Output Boolean equations and their degree-allowed localizations transfer by substitution.

**Proof, lift to weights.** Replace every occurrence of 1-s_i^2 by t_i^2 using the circle identities. A weighted coefficient square is then an amplitude square of degree at most eight, as displayed. Cap-weighted tests give amplitude squares of degree at most four inside the cap localization, hence total degree at most eight.

**Proof, weights to lift.** Define Gamma on monomials through degree eight by

    Gamma(s^alpha t^beta)=0 if any exponent is odd;
    Gamma(s^(2alpha) t^(2beta))
      =Lambda(v^alpha(1-v)^beta) otherwise.

Circle identities follow immediately. Decompose any degree-four Q into parity classes:

    Q=sum_epsilon s^(epsilon_s) t^(epsilon_t) Q_epsilon(s^2,t^2).

Cross products of different parity classes have zero Gamma expectation. Each diagonal term becomes

    Lambda(v^(epsilon_s)(1-v)^(epsilon_t)
           Q_epsilon(v,1-v)^2)>=0.

Its weight length plus twice its remaining coefficient degree is at most four. This proves bare amplitude square positivity. Repeating the argument for degree-two Q with the even cap multiplier gives the weighted cap equivalence. QED.

Thus the missing conditioning can be imposed as an ordinary degree-eight moment problem on a product of circles, rather than a manually chosen collection of quartic weighted-square inequalities. This is a reformulation, not a universal positivity certificate for overlap.

## 7. The coefficient-alphabet route in these variables

Suppose the coefficient pairs (a_i,b_i) take r distinct values (alpha_s,beta_s) on a padded index interval. For a fixed assignment of indices to types, define integer counts N_s and N_{k,s,t}. Then

    I=sum_s N_s alpha_s beta_s,
    c_k=sum_{s,t} N_{k,s,t} alpha_s beta_t.

This expresses the exact factorization equations using at most 2r coefficient variables, or 4r real amplitude variables on 2r circles, regardless of the support size. Monic endpoints remain explicit fixed-value constraints. All support geometry remains in the integer representation counts; it has not disappeared.

A uniform polynomial bound in r would prove the entire conjecture by the existing alphabet tensor argument. No such bound is obtained here. Nor does generic finite convergence of an optimization hierarchy imply an order bound uniform over these integer coefficient arrays.

## 8. Stronger numerical test: inconclusive

A separate exploratory program tested the fully localized degree-four system for m=7,n=13 at fixed target overlap 21/20. It included 503 additional localizing blocks of size 17, besides the 143-dimensional bare Gram matrix, and imposed the polynomial equalities through exact rational affine parametrization.

The saved numerical iterate has nonzero cone residual (about 0.00163 in the implementation's scaling). It is not a feasible-point certificate. No exact dual infeasibility certificate was obtained either. No conclusion about feasibility, the optimum, or the full P_4 approach is drawn from that run.

The exact result is ONLY the G_4 witness at 6/5 and its rigorously verified tensor amplification.

## 9. Literature and transfer limits

1. David Zhang, MathOverflow report dated 16 June 2026, under “Why do polynomials with coefficients 0,1 like to have only factors with 0,1 coefficients?” His reported cofactor-degree-four certificates follow structural tree search; they do not assert unbranched total-degree-four sufficiency. The reported degree-66 computation is not independently reproduced here.
2. J.-B. Lasserre, “Global Optimization with Polynomials and the Problem of Moments,” SIAM Journal on Optimization (2001), DOI 10.1137/S1052623400366802. This supplies the general moment/localizing-matrix framework, not the dimension-independent dice inequality.
3. Jie Wang, “Strengthened Complex Moment Hierarchies and Finite Convergence over Spheres,” arXiv:2404.07125v4, revised 14 July 2026. The current version proves a generic finite-convergence statement over a sphere under finiteness and nondegeneracy assumptions on minimizers, and studies normality-inspired PSD blocks. It does not supply a uniform degree bound for the singular product-of-circles dice family. The April 2024 version has a different title and scope; those versions should not be conflated.

The exact circle lift makes compact moment techniques directly applicable as formulations, but it does not license importing generic finite-convergence assumptions into this conjecture.

## 10. Verification and remaining theorem

From this directory run:

    python verify_square_positive.py exact_square_positive_7_13.json

No optimization package is needed for verification. The verifier regenerates the polynomial constraints, checks exact integers/rationals, and verifies the exact PSD certificate. It is not a Lean formalization or an independent external audit.

The missing global result remains either a support-independent overlap bound using sufficient conditioned positivity, or an arithmetic/coefficient-type bound. Neither has been proved. This pass decisively excludes the bare-square-positive degree-four relaxation and gives a precise, independently checkable stronger formulation for continuing the global attempt.
