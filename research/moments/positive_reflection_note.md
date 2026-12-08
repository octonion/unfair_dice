# A positive-matrix analogue of the Monthly argument

## Scope

This note derives exact reformulations and identities for the full unfair-dice
conjecture, without restrictions on factor supports or degrees. It does not prove
the proposed reflection inequality or the full conjecture. No publication-novelty
claim is made. The accompanying standard-library Python script checks identities
in exact rational arithmetic; it is not a search certificate for the conjecture.

## 1. Normalization and the original saturation step

Let A=sum a_i x^i and B=sum b_j x^j be monic nonnegative real polynomials,
and let C=AB be Boolean. Remove initial powers of x so C(0)=1. If m=deg A,
n=deg B, then a_0=b_0=a_m=b_n=1, and all factor coefficients lie in [0,1].
Indeed, a_0 b_0=1 while c_m>=b_0 and c_n>=a_0.

Set U=AB*, where B*=x^n B(x^-1), and N=C(1). With zero padding,

    u_n = sum_i a_i b_i = 1 + sum_(i>0) a_i b_i.

If u_n<=1, the positive-index diagonal products vanish. The recurrence
c_k=a_k+b_k+sum_(0<i<k) a_i b_(k-i) proves Booleanity by induction.
This is the saturation-and-induction mechanism of Christopher D. Long's
solution to Monthly Problem 12531. In that proof B=B*, so u_n=c_n=1.

## 2. The sum-fibre projection

Let S=supp A, T=supp B, and use the orthonormal basis e_(i,j) of
H=C^S tensor C^T. Put w_(i,j)=a_i b_j and

    v_s = sum_(i+j=s) sqrt(w_(i,j)) e_(i,j),
    P = sum_s v_s v_s*.

Different fibres are orthogonal and ||v_s||^2=c_s. Consequently P is an
orthogonal projection precisely when all nonzero c_s equal 1. Its matrix is

    P_((i,j),(k,l)) = sqrt(a_i b_j a_k b_l) 1_(i+j=k+l).

Define partial transposition on the second coordinate by

    (P^Gamma)_((i,j),(k,l)) = P_((i,l),(k,j)).

Then

    P^Gamma = sum_d z_d z_d*,
    z_d = sum_(i-j=d) sqrt(a_i b_j) e_(i,j).

Thus P^Gamma is positive semidefinite, with nonzero eigenvalues
sum_(i-j=d) a_i b_j=u_(n+d).

This positivity holds even without Booleanity. The conjecturally needed
property is the upper bound P^Gamma<=I, not positivity alone.

If B is reciprocal, the permutation J e_j=e_(n-j) gives
P^Gamma=(I tensor J) P (I tensor J)*. Thus reflection preserves projection
structure in the symmetric case used in the Monthly proof.

## 3. Saturation after reflection

For r>0 with a_r b_r>0, the principal block of I-P^Gamma on e_(0,0),e_(r,r) is

    [ 0                  -sqrt(a_r b_r) ]
    [ -sqrt(a_r b_r)       1-a_r b_r     ].

Its determinant is -a_r b_r<0. Therefore P^Gamma<=I implies diagonal exclusion
and proves Booleanity. Conversely Boolean factors with Boolean product have
unique sums, P=I on H, and P^Gamma=I. Thus the reflected-contraction statement
for this precise class is equivalent to the full conjecture, not an established
lemma.

## 4. Cubic reflection criterion

Autocorrelation gives UU*=CC*. In particular

    sum u_k = N,       sum u_k^2=N.

Therefore the exact nonnegative defect is

    E_3(A,B) = sum_k u_k(u_k-1)^2 = sum_k u_k^3-N.

A sufficient and equivalent global inequality is

    sum_k u_k^3 <= sum_k c_k^3 = N.

Equality follows and every nonzero u_k equals 1. The central coefficient gives
diagonal exclusion and induction finishes the proof. In matrix notation this is

    Tr((P^Gamma)^3) <= Tr(P^3).

The first two traces are already equal; the third is the first potentially
useful extra moment. This inequality is not proved in this note.

## 5. Exact expansion by ordered triple correlations

For a finite real sequence a, define

    D_A(h)=sum_i a_i a_(i+h) (a_i-a_(i+h)),  h>0,
    T_A(p,q)=sum_i a_i a_(i+p) a_(i+p+q),   p,q>0,
    E_A(p,q)=T_A(p,q)-T_A(q,p).

Define D_B,E_B likewise. All sums are finite with zero padding. For arbitrary
finite real sequences, not just admissible dice factors,

    sum(AB*)_k^3 - sum(AB)_k^3
      = 3 sum_(h>0) D_A(h)D_B(h)
        +3 sum_(p,q>0) E_A(p,q)E_B(p,q).

Proof: expand both cubic sums and classify the three A-indices. All-equal terms
cancel. With exactly two distinct indices, set
X_A(h)=sum a_i^2 a_(i+h), Y_A(h)=sum a_i a_(i+h)^2.
The difference is 3(X_A-Y_A)(X_B-Y_B). With three distinct indices and successive
gaps p,q, the difference is
6 sum_(p,q) T_A(p,q)(T_B(p,q)-T_B(q,p)).
Symmetrizing in p,q gives the displayed formula.

If A is reciprocal, both D_A and E_A vanish by changing i to its reflected
index, recovering cubic reflection invariance. For arbitrary supports the
weighted pair- and triple-correlation defects need not vanish. Under Booleanity
the right-hand side equals the nonnegative defect E_3; a proof of the opposite
inequality would finish the entire conjecture. No such sign argument is claimed.

## 6. Tensor amplification of the normalized cubic moment

Define R(A,B)=(sum u_k^3)/N. It is at least 1 for every admissible pair.
Choose M>deg C and take t-fold carry-free products of A(x^(M^r)),B(x^(M^r)).
(The tensor exponent can equally be denoted t to avoid confusion with C(1).)
All coefficients multiply digitwise, including those of U. Hence

    R(A_t,B_t)=R(A,B)^t.

Any absolute upper bound R(A,B)<=K, uniform in degrees and supports, forces
R(A,B)=1 and proves the conjecture. More generally a subpolynomial bound in
product degree suffices. This statement is a reduction, not the required bound.

## 7. A global property retained by ordinary polynomial grading

The kernel of P contains no nonzero product vector. Indeed, if x tensor y is
orthogonal to every v_s, then all coefficients of

    (sum_i sqrt(a_i)x_i z^i)(sum_j sqrt(b_j)y_j z^j)

vanish. Since C[z] has no zero divisors, x=0 or y=0. This uses the ordinary
integer sum, not addition modulo an integer. It does not, by itself, imply
positivity of I-P^Gamma.

## 8. Exact controls against overstrong shortcuts

### Coefficient caps are insufficient, even with monic endpoints

Take A=1+x/2+x^3, B=1+x/2+x^7. Their product has coefficients

    (1,1,1/4,1,1/2,0,0,1,1/2,0,1),

all in [0,1], and both endpoint saturation identities hold. But AB* has
coefficient 5/4 at degree 7. Its cubic sum exceeds that of AB by 3/16.
Thus replacing Booleanity by coefficient caps loses a necessary hypothesis.
In matrix language P is a positive contraction but is not a projection.

### Cyclic grading is insufficient even when the output is Boolean

Modulo x^21-1, put

    A=1+x^20+(x+x^4+x^7+x^13)/2,
    B=1+x^3+x^9.

Both displayed representatives have constant and leading coefficient 1. The
cyclic product AB is Boolean, but cyclic A(x)B(x^-1) has coefficient 3/2.
Thus the sum-fibre projection construction and positivity alone, with cyclic
rather than ordinary grading, do not give reflected contractivity.
This is not a counterexample to the polynomial conjecture.

## 9. Verification and research target

The checker verifies the autocorrelation second-moment identity and the full
cubic expansion on 250 rational sequence pairs, plus both explicit controls.
It also checks the negative two-coordinate determinant algebraically.

The constructive target is a dimension-independent bound for the normalized
cubic reflected moment, exploiting projection idempotence and ordinary finite
additive grading together. Neither this bound nor reflected contractivity has
been established here.

### Contextual sources

- Christopher D. Long, solution to American Mathematical Monthly Problem 12531,
  “Uniform Distribution by Rolling Two Dice,” especially p. 2.
- Luca Ghidelli, arXiv:2209.09843, for the conjecture and the classical reciprocal case.
- Wei-Jie Jiang, Jing-Tao Qiu, Xiao-Dong Yu, “Spectral bounds for the partial
  transpose,” arXiv:2609.06617v1, for adjacent matrix-spectral methods. Its theorems
  are not asserted to imply the required reflected-contraction inequality.
