# Unfair dice: global overlap, tensor-stable relaxations, and coefficient alphabets

Research checkpoint, 14 October 2026.

## Scope and status

The target is the unrestricted unfair 0–1 polynomial conjecture. This note does not prove it. It establishes (i) an exact computer-assisted obstruction to a specified unbranched degree-four box-moment approach, (ii) tensor amplification of that obstruction in arbitrary degrees, and (iii) a coefficient-alphabet strengthening of the existing tensor reduction. The witness is not a polynomial factorization and is not a counterexample to the conjecture.

## 1. Normalization and actual overlap

After removing powers of x, a hypothetical monic nonnegative factorization AB=C with C Boolean has a_0=a_m=b_0=b_n=1 and all a_i,b_j in [0,1]. Indeed, a_0b_0=1, while the monic endpoints imply a_0<=c_n<=1 and b_0<=c_m<=1. Endpoint comparison similarly bounds every coefficient.

Pad both sequences by zero and define I(A,B)=sum_i a_i b_i. Then I>=1. Under the factorization hypotheses, I=1 is equivalent to both factors being Boolean. For the forward implication, a_i b_i=0 for i>0; induction on k in c_k=a_k+b_k+sum_{0<i<k}a_i b_{k-i} makes a_k,b_k Boolean. For the reverse implication, a common positive Boolean coefficient at a positive index makes the corresponding c_k at least two.

For M>m+n, carry-free tensor powers satisfy I(A_N,B_N)=I(A,B)^N and have degree exponential in N. Therefore any uniform degree-subpolynomial bound on I implies the conjecture.

## 2. The precisely defined degree-four core relaxation

Write c_k=sum_{i+j=k}a_i b_j and let a_0=a_m=b_0=b_n=1. A box literal means v or 1-v for an interior coefficient variable v. Define H_4(m,n) to consist of real linear functionals L on polynomials of total degree at most four such that:

1. L(1)=1.
2. L(product of s box literals)>=0 for 0<=s<=4, with repetitions allowed.
3. L((1-c_k) product of s box literals)>=0 for 0<=s<=2.
4. L(c_k^2-c_k)=0 for all k.

All genuine admissible coefficient vectors induce such a functional by evaluation. This is a box-product (linear-programming) relaxation, not a sum-of-squares relaxation. In particular it does not require L(q^2)>=0 for every polynomial q of degree at most two.

### Automatic saturation

For w=a_i b_j, condition 3 implies L(w(1-c_{i+j}))>=0, interpreting endpoint coefficients as constants. Summing over i+j=k gives L(c_k-c_k^2)=0. Thus each summand is zero. The endpoint sums c_m,c_n contain a unit term. The cap and box inequalities force the remaining terms and their allowable monomial multiples to have zero moment.

The supplied finite witness passes additional low-degree localized equalities beyond this core. The tensor theorem below is stated for H_4 exactly as defined; it does not assert tensor stability for every conceivable strengthening of that system.

## 3. Exact pseudomoment lemma

There exists a rational functional L in H_4(7,13) such that

I_L = 4509000532090772159626604257212331652075716599518050643695078449 /
      2477239396282752301885585289756018583824523948052539040446896804
    > 9/5.

For display only, I_L is approximately 1.8201714936621791.

The data use 16 variables after substituting b_6=b_7=0. Monomials forced to zero at the anchored output indices 7 and 13 are eliminated. There are 3,424 remaining moments through degree four.

The solver-independent verifier regenerates and checks 1,255 equalities (including normalization) and 52,637 nonnegativity constraints. Equalities include the Boolean output equations, endpoint zero relations, and edge saturation equations, with monomial multipliers up to total degree four when allowed by their degree. Inequalities include all box products through degree four and the stated localized output caps. All verification uses exact integers after putting rational moments over a common denominator. Its bit length is 211.

A numerical LP was used only to discover an active face. Sparse rational elimination reconstructed the witness. The final verifier does not use the numerical solver, saved constraint matrices, or floating-point sign tests.

Run:

    python verify_pseudomoment.py exact_pseudomoment_7_13.json

This is a computer-assisted lemma, not a Lean formalization or an independent human audit.

## 4. Tensor stability and an all-degree obstruction

### Theorem

If L belongs to H_4(m,n), then for every positive integer N and integer M>m+n there is a functional L_N belonging to H_4(m S_N,n S_N), where S_N=1+M+...+M^(N-1), whose overlap is I_L^N.

### Proof

Take N independent blocks of formal coefficient variables and use the tensor product of their functionals. For a new index u with base-M digits u_t, substitute the new A coefficient by product_t a_(u_t)^(t); if any digit is outside 0,...,m the coefficient is zero. Do the same for B. A polynomial of total degree at most four in the new coefficients pulls back to degree at most four in each block, so the tensor functional is defined.

There are no carries: c'_k=product_t c_(k_t)^(t). Consequently

L_N((c'_k)^2)=product_t L(c_(k_t)^2)
             =product_t L(c_(k_t))=L_N(c'_k).

Every new box literal is either a product of old literals or can be expanded by

1-product_t v_t = sum_t (1-v_t) product_(s<t) v_s.

Thus a product of at most four new literals expands into a positive sum of block products, each block containing at most four old literals. This preserves box positivity.

For cap positivity, use

1-product_t c_t = sum_t (1-c_t) product_(s<t) c_s,

and expand at most two accompanying new box literals. The distinguished block uses a base cap inequality with at most two literals. In earlier blocks, c_s is a sum of nonnegative coefficient products of degree at most two, multiplied by at most two literals; box positivity through degree four applies. Remaining blocks use box positivity. Every term is nonnegative.

Finally, the overlap is a sum over digit vectors and factorizes into I_L^N. This proves the theorem.

### Corollary

For M=21 and the exact witness above, the total degree is D_N=21^N-1 and the relaxed overlap exceeds (9/5)^N. Therefore no universal constant bound, or D^{o(1)} bound, for overlap is valid on the family H_4(m,n).

Equivalently, no certificate confined to the generators defining this particular degree-four core relaxation can establish such a bound uniformly. This does NOT rule out higher degree, structural branching, extra algebraic information, or genuine square-positivity constraints. In particular it says nothing against Zhang's separately branched certificates with cofactor degree at most four.

## 5. A simple square detects the missing compatibility

The exact same functional satisfies

L((a_1-b_1)^2)
= -341775558213922275674931467849228632983496413326096536873007761 /
    2477239396282752301885585289756018583824523948052539040446896804
< -1/8.

Thus it cannot come from any probability distribution on coefficient vectors. It is rejected even by positivity of a linear polynomial's square. This gives a specific additional type of constraint rather than merely requesting more box terms.

A genuine degree-four moment approach should require the matrix (L(z_i z_j)), indexed by monomials of degree at most two, to be positive semidefinite, with suitable localized positivity. No uniform overlap bound for that stronger relaxation is proved here. A single example of failure of a weaker relaxation does not establish that the stronger one succeeds.

## 6. Coefficient-alphabet compression

Let r(A,B) be the number of distinct paired coefficient values (a_i,b_i) after zero padding to one common interval 0,...,M-1, where M>deg(AB). The pair (0,0) is included if present.

### Theorem

If absolute constants C,c exist such that every admissible pair satisfies

I(A,B)<=C r(A,B)^c,

then the entire unfair dice conjecture follows.

### Proof

Fix a pair with r coefficient types. A paired coefficient of the N-fold carry-free tensor is a componentwise product of N original pairs. Commutativity makes it depend only on the multiplicities of the r types, so

r(A_N,B_N)<=binomial(N+r-1,r-1).

The proposed bound gives

I(A,B)^N <= C binomial(N+r-1,r-1)^c.

The right side is polynomial in N for the fixed original pair. Taking Nth roots yields I(A,B)<=1 and hence Boolean factors.

More generally the same proof works for any universal bound F(r) with log F(r)=r^{o(1)}. Constants may depend on a fixed coefficient field, provided the bound is uniform over all degrees and all pairs in that field; tensoring does not change the field.

This is a reduction, not an established coefficient-alphabet bound. Arbitrary nonnegative sequences with a small alphabet can have very large overlap; any proof must retain the exact Boolean convolution and finite endpoint hypotheses.

## 7. Literature checks and their limitations

David Zhang's MathOverflow report dated June 16, 2026 states verification through product degree 66, using structural branching followed by positivity certificates. The stated degree at most four is a bound on cofactors after branching, not an unbranched total-degree-four theorem. His repository README still separately states degree 45. This note does not independently rerun his entire computation.

- https://mathoverflow.net/questions/339137/why-do-polynomials-with-coefficients-0-1-like-to-have-only-factors-with-0-1
- https://github.com/dzhang314/ZeroOnePolynomials

Metya and Mukherjee, Approximate Uniformity in Finite Convolution Models, arXiv:2609.38243v1, September 29, 2026, study fixed-interval convolution approximation, including negative-root entropy and reconstruction constraints. Their stated results do not provide the arbitrary-support overlap inequality sought here.

- https://arxiv.org/html/2609.38243v1

## 8. Remaining mathematical tasks

The full conjecture remains unresolved in this work. The useful new distinction is between independent positivity of box products and joint positivity of polynomial squares. The exact witness rules out the specified weak, tensor-closed relaxation at all degrees, not the conjecture. The coefficient-alphabet theorem supplies another genuinely arbitrary-support target that is not addressed by that relaxation. The missing result remains a uniform bound using sufficient exact factorization compatibility; neither a universal Gram-positive bound nor a coefficient-alphabet bound is proved here.
