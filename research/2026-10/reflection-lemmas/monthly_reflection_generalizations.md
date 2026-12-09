# Generalizations of the proof of Monthly Problem 12531

## Provenance and scope

Christopher D. Long's solution to *American Mathematical Monthly* Problem 12531,
“Uniform Distribution by Rolling Two Dice” (problem proposed in 2025(5), p. 456),
normalizes the probability generating polynomials to a factorization of
`1+x+...+x^(N-1)`. Unit-circle roots imply reciprocity of the real factors; a
saturated coefficient then gives diagonal exclusion, and coefficient induction
gives Boolean factors. The final evaluation at 1 proves compositeness of N.

The deductions below are elementary consequences and generalizations of that
mechanism. No claim of publication novelty is made for the known reciprocal
case. The full unfair-dice conjecture is not proved here.

## 1. Two saturated coefficients

Let A,B be monic nonnegative real polynomials, with AB=C Boolean and C(0)=1.
Write m=deg A, n=deg B, D=m+n; all coefficient sequences are extended by zero
outside their ranges. Since a0 b0=1, c_m>=b0, c_n>=a0, and c_m,c_n<=1, both
constant coefficients equal 1. Consequently all coefficients of A and B belong
to [0,1].

Define A*(x)=x^m A(1/x), B*(x)=x^n B(1/x), and a*_i=a_(m-i), b*_i=b_(n-i).
The coefficients c_n=c_m=1 are saturated by a0 b_n and a_m b0, respectively.
Hence, for every i>0,

    a_i b*_i = 0,       a*_i b_i = 0.                     (1)

These conclusions also hold when C is merely coefficientwise bounded above by
1, provided A and B have constant and leading coefficients 1.

## 2. The four-corner identity

For i>0 set x=a_i, y=b_i, u=a*_i, v=b*_i. Equation (1) gives xv=uy=0, whence

    (x+y-u-v)^2 = (x-u)^2+(y-v)^2+2xy+2uv.               (2)

In particular,

    (a_i-a*_i)(b_i-b*_i) = a_i b_i+a*_i b*_i >= 0.       (3)

Thus the reciprocity defects have the same weak sign at every index. This is
not a claim that either defect vanishes.

If x+y=u+v, equation (2) forces x=u, y=v, and xy=uv=0. This supplies a degree-two
conditional positivity certificate for reciprocity transfer and overlap
exclusion.

## 3. Exact reciprocity-depth theorem

For any normalized polynomial F, let nu(F-F*) be the least exponent with a
nonzero coefficient, with nu(0)=infinity. Under the capped-product hypotheses,

    nu(C-C*) = min{nu(A-A*),nu(B-B*)}.                    (4)

Proof: put Delta_A=A-A*, Delta_B=B-B*. The exact identity

    C-C* = A Delta_B+B* Delta_A

shows that at the first index r where either factor defect is nonzero, the
product defect is Delta_A[r]+Delta_B[r]. Their signs agree by (3), so they
cannot cancel. If both defects vanish, the identity also proves (4).

Consequences:

* If c_i=c_(D-i) for 0<=i<=r, then a_i=a_(m-i) and b_i=b_(n-i) throughout that
  prefix. When C is Boolean, the corresponding factor coefficients are Boolean,
  by induction using diagonal exclusion from (2).
* If C=C*, then A=A* and B=B*. When C is Boolean, the factors are Boolean. This
  proves the classical reciprocal-output case without invoking the roots.
* Let m be the smaller factor degree. Equality of the two output prefixes through
  floor((m-1)/2) already makes the smaller factor reciprocal. The support theorem
  below then proves both factors Boolean.
* A normalized nonreciprocal Boolean polynomial C has no nonnegative polynomial
  H such that CH is a normalized reciprocal Boolean polynomial. Such a product
  would force C itself to be reciprocal by (4).

The reciprocal-output unfair-dice theorem is recorded in L. Ghidelli,
*Progress on the unfair 0-1-polynomials conjecture using linear recurrences and
numerical analysis*, arXiv:2209.09843, Introduction. Here the point is the exact
local transfer mechanism and its continuous capped-product formulation.

## 4. Support symmetry, rather than equality of coefficients

Suppose only the support of B is invariant under i -> n-i. If a_i b_i>0 for some
i>0, then b*_i>0 as well, contradicting (1). Thus a_i b_i=0 for every i>0.
The standard coefficient induction now proves A and B Boolean.

More generally, let U_B={v:b_v=1}. At every v in U_B, c_v=1 is saturated by
its term a0 b_v. Thus

    a_i b_(v-i)=0       (i>0, v in U_B).                  (5)

The analogous statement holds with A and B exchanged. Therefore any common
positive index r must satisfy

    a_(u-r)=0 for every u in U_A,
    b_(v-r)=0 for every v in U_B.                         (6)

This provides a multiple-anchor version of the Monthly reflection argument.
If every possible common positive index is covered by a reflected support
about some unit coefficient of either factor, diagonal overlap is impossible.
Full reflection symmetry is only one way to obtain this cover.

## 5. A global reciprocity-defect formulation

Let Delta_A=A-A*, Delta_B=B-B*, and use the Hadamard (coefficientwise) product.
Equation (3) states

    [x^i](Delta_A odot Delta_B)=a_i b_i+a*_i b*_i >= 0     (i>0),

while the constant coefficient is zero. Writing
I(A,B)=sum_i a_i b_i, this also gives

    <Delta_A,Delta_B> = I(A,B)+I(A*,B*)-2.                (7)

For an admissible Boolean product, each overlap on the right is at least 1.
Moreover I(A,B)=1 if and only if A and B are Boolean: diagonal exclusion implies
Booleanity by induction, and Boolean factors cannot both contain the same
positive exponent because that would give two unit contributions to that
coefficient of the product.

Consequently the full conjecture is equivalent to

    Delta_A odot Delta_B = 0.                            (8)

This is an equivalent target, not a proof. Its interpretation matters: the
factors need not be reciprocal. Their nonreciprocity must have disjoint
coefficient supports. For example,

    A=1+x+x^3, B=1+x^10+x^30

have a Boolean product, although neither factor is reciprocal; their defects
are x-x^2 and x^10-x^20.

## 6. Universal first-fractional-split normal form

Assume an admissible non-Boolean pair exists, and let r be the first index where
any of a_i,b_i,a*_i,b*_i is non-Boolean. All earlier coefficients in both directions
are Boolean. Thus

    L=sum_(0<i<r) a_i b_(r-i),
    R=sum_(0<i<r) a*_i b*_(r-i)

are nonnegative integers. Set

    s=c_r-L=a_r+b_r,
    t=c_(D-r)-R=a*_r+b*_r.

Since the output is Boolean, s,t belong to {0,1}. If s=t, identity (2) forces
all four new coefficients to be Boolean, contrary to the choice of r. Hence,
after optionally reversing the whole factorization,

    (a_r,b_r,a*_r,b*_r)=(alpha,1-alpha,0,0), 0<alpha<1.    (9)

Every hypothetical counterexample has this normal form, regardless of degrees
and support sizes, and also satisfies all multiple-anchor zeros (6). The
remaining global problem is to rule out a finite completion of (9) satisfying
every Boolean convolution equation. No such exclusion is established here.

At a general step with preceding Boolean outer coefficients, the exact local
transition table is:

| (s,t) | Possibilities |
|---|---|
| (0,0) | (x,y,u,v)=(0,0,0,0) |
| (1,1) | (1,0,1,0) or (0,1,0,1) |
| (1,0) | (alpha,1-alpha,0,0), 0<=alpha<=1 |
| (0,1) | (0,0,alpha,1-alpha), 0<=alpha<=1 |

This is a conditional structure theorem. It does not establish a uniform
unconditioned moment certificate or a terminating branching algorithm.

## 7. Why a fixed boundary window cannot suffice

Let L>=1 and

    T_L(x)=sum_(j=0)^L binom(2j,j)/4^j * x^j.

Choose m=3L+1, n=6L+2, and put

    A_L=T_L+x^m,  B_L=T_L+x^n.

Since the full series (1-x)^(-1/2) squares to (1-x)^(-1), coefficients 0 through L
of T_L^2 equal 1, and all its coefficients are in [0,1]. The four blocks in

    A_L B_L = T_L^2+x^m T_L+x^n T_L+x^(m+n)

have disjoint supports. Therefore every product coefficient is in [0,1]; the
first L+1 product coefficients equal 1, the leading coefficient equals 1, and
the preceding L high coefficients equal 0. Yet a_1=b_1=1/2, and, for example,
the interior product coefficient c_(m+1)=1/2 is not Boolean.

Thus arbitrarily long Boolean windows at both ends, together with all global
coefficient caps, can coexist with an oriented fractional split. This is not
a counterexample to unfair dice. It shows that a proof must use the Boolean
equations deeper inside the product, not just a fixed window at the two ends.

## Verification

`check_reflection_lemmas.py` uses exact rational arithmetic. It checked the
saturation identities, the four-corner identity and the reciprocity-order
identity on 1,583 capped pairs retained from 20,000 seeded random trials, and
checked the boundary-window construction for L=1,...,30. These are sanity
checks; the general results are proved above and do not rest on finite tests.
