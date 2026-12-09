# Unfair dice: arithmetic finite-completion certificates

Research checkpoint, 14 October 2026.

## Status

This note proves necessary conditions, a family exclusion, a joint dual certificate,
and a fixed-factor finite-state reduction under a spectral hypothesis. It does not
prove the full unfair-dice conjecture or the entire spacing-five trinomial family.
The mathematical claims below have direct proofs; no newly announced theorem from
an external manuscript is assumed in those proofs.

## 1. Rational closure before recurrence analysis

Suppose P_a(x)=1+a x^b+x^k divides a monic Boolean polynomial C, where
0<a<1 and 0<b<k. Then a is an algebraic integer: the roots of P_a are
roots of C and hence algebraic integers, and its coefficients are their
symmetric functions. Let f(t) be a's monic minimal polynomial of degree d.
Writing a_1,...,a_d for the conjugates, define

    N_a(x) = product_i (1+a_i x^b+x^k)
           = (-1)^d x^(bd) f(-(1+x^k)/x^b).

This is a monic integer polynomial with constant term 1 and degree dk.
Its displayed factors are pairwise coprime, because the difference of
two is (a_i-a_j)x^b, and neither vanishes at zero. Every displayed factor
divides C by conjugation, so N_a divides C.

Consequently there is H in Z[x] such that

    C=N_a H,       Q=C/P_a=V_a H,       V_a=N_a/P_a.

Conversely, any H with N_a H Boolean, constant term 1, and V_a H
coefficientwise nonnegative produces the requested factorization.
An arbitrary nonzero multiple may first have its initial power of x removed.

For a general fixed monic algebraic factor A with constant term 1,
replace the product of conjugates by their monic least common multiple L_A.
The product is generally too large: distinct conjugates can share factors.
The least common multiple is Galois invariant and has integral coefficients,
so L_A is in Z[x]. The same argument gives

    C=L_A H,       B=(L_A/A)H,       H in Z[x].

## 2. A branch-independent real-conjugate obstruction

Set theta=b/k and

    kappa(b,k)=theta^(-theta) (1-theta)^(-(1-theta)).

If a has a real conjugate beta <= -kappa(b,k), then P_a divides no
nonzero Boolean polynomial, regardless of the signs of a proposed cofactor.

Proof. The minimum of t^(-b)+t^(k-b) over t>0 is kappa(b,k), attained
at t^k=b/(k-b). Thus 1+beta t^b+t^k has a positive real zero. The
conjugate polynomial P_beta must divide C, which is impossible because
C(t)>0 for every positive t. Equality in the threshold also gives a
positive zero.

### Explicit non-totally-real parameter

Let a be the positive root of

    f(t)=t^4+4t-1.

This polynomial is irreducible modulo 3. One checks that its reduction
has no linear root and is divisible by none of the three monic
irreducible quadratics over F_3. Its derivative has exactly one real
zero, at -1, so f has precisely two real roots and two nonreal roots.
In particular a is an algebraic unit, but is not totally real.
Numerically a is approximately 0.249038376398374; this decimal is only
for identification.

There is a real conjugate beta<-33/20, since

    f(-2)=7>0,
    f(-33/20)=-30079/160000<0.

For k>=5b, theta<=1/5 and kappa is increasing on 0<theta<=1/2. Hence

    kappa(b,k) <= (5/4)*4^(1/5) < 33/20,

where the last inequality follows from the exact fifth-power difference

    (33/20)^5 - 3125/256 = 72893/3200000 > 0.

Therefore P_a divides no Boolean polynomial for ANY integers b>=1,
k>=5b. No recurrence-tree enumeration is needed.

For b=5,k=31, the audit script separately checks the canonical bit sequence
from the preceding discussion and its paired deviation at 2k,3k. At this
algebraic parameter the canonical sequence first becomes negative at 222,
while the paired-deviation sequence first becomes negative at 397. All
signs are certified after reduction modulo f and rational interval
isolation of a. The paired coefficient at 222 is approximately
0.1708902891811586. Thus a long nonnegative prefix does not indicate a
possible finite completion.

## 3. Joint spectral and cofactor-positivity certificate

Fix a Boolean prefix

    F(x)=sum_(n=0)^J c_n x^n,     c_0=1.

A finite completion would have C=F+x^(J+1)E with E having Boolean
coefficients e_s, all but finitely many zero. Select roots alpha_1,...,alpha_m
of N_a inside the unit disk and set

    z_l = -alpha_l^(-J-1) F(alpha_l).

Then all these equations must use the SAME future digits:

    z_l = sum_(s>=0) e_s alpha_l^s.

Define g_s=[x^s](1/P_a), taking g_s=0 for s<0, and

    u_t=[x^(J+1+t)] F/P_a.

The future cofactor coefficients are

    q_(J+1+t)=u_t+sum_(s=0)^t g_(t-s)e_s >= 0.

For arbitrary w_1,...,w_m in C and finitely supported nonnegative real
multipliers lambda_0,...,lambda_T, let

    d_s=Re sum_l conjugate(w_l) alpha_l^s,
    v_s=d_s+sum_(t=s)^T lambda_t g_(t-s),

where the inner sum is zero for s>T. Every finite completion satisfies

    Re sum_l conjugate(w_l) z_l
        <= sum_(t=0)^T lambda_t u_t + sum_(s>=0) max(0,v_s).       (D)

Proof. Substitute the common digit expansion in the left side. The
identity

    sum_s e_s v_s
      = Re sum_l conjugate(w_l)z_l
        + sum_t lambda_t(q_(J+1+t)-u_t)

and nonnegativity of the q's give (D), since 0<=e_s<=1. The infinite
sum converges: outside the finite correction window it is bounded by a
finite sum of geometric sequences.

A strict violation of (D) excludes EVERY finite completion of that
prefix, including every subsequent deviation pattern. For K>T,

    sum_(s>=K) max(0,d_s)
      <= sum_l |w_l| |alpha_l|^K/(1-|alpha_l|),

so a proposed strict certificate is verifiable by a finite computation
with certified algebraic-number or interval arithmetic.

For repeated roots, replace evaluations by derivative jets of
-alpha^(-J-1)F and use binomial(s,r)alpha^(s-r) in the digit vectors.
The tails still converge because polynomial factors times geometric
sequences are summable.

### Why the joint constraint is stronger

At sample points r and -r, with 0<r<1, a common digit sequence gives

    z_+ - z_- = 2 sum_(s odd) e_s r^s,
    0 <= z_+ - z_- <= 2r/(1-r^2).

Testing each coordinate against its own admissible range does not
recover this relationship. More generally, the joint support bound uses
sum_s max(0,sum_l d_(l,s)), rather than the weaker
sum_l sum_s max(0,d_(l,s)). The cofactor multipliers in (D) retain a
further compatibility condition that an unweighted spectral bound drops.

This is a necessary-condition certificate, not a completeness theorem.
The support inequalities relax Boolean digits to their convex hull;
a prefix can pass them without possessing a single admissible Boolean
completion. One must not confuse membership in that convex hull with
existence of a common digit word.

The quartic example in section 2 is already the simplest such certificate:
a conjugate factor has a positive root alpha in (0,1). For the prefix F=1,
J=0, take w=-1 and lambda=0. The left side is 1/alpha>0 while every
right-side positive part is zero.

## 4. Arithmetic pruning of exceptional zero events

Along a fixed Boolean prefix, all q_n are integer polynomials in a.
A nonstructural free choice requires

    q_(n-b)(a)=q_(n-k)(a)=0.

Its minimal polynomial must therefore be a monic irreducible factor
over Z of the gcd of those two polynomial expressions. Nonmonic
irreducible factors cannot supply actual finite-factorization parameters.
The case where both expressions are identically zero is structural and
must NOT be pruned.

A useful uniform lemma is that

    T_L^(p)(t)=sum_(i=0)^L (-t)^i binomial(p+i,p)

has no root in (0,1) that is an algebraic integer. For p>=1, the
Enestrom-Kakeya bound applied after t -> -t gives modulus at most
L/(L+p)<1 for every root. If an algebraic integer were a root, all its
conjugates would have modulus <1, contradicting the fact that its
nonzero norm is an integer. For p=0 the polynomial is a geometric sum
and all its zeros have modulus 1. L=0 is immediate.

For completeness, the coefficient-ratio root bound follows from the
nondecreasing-coefficient unit-disk bound. If 0<c_0<=...<=c_L, then
(1-z)sum c_i z^i has coefficients c_0,c_1-c_0,...,c_L-c_(L-1),-c_L;
for |z|>1 the last term strictly dominates the sum of the others.
Scaling z by max_i c_i/c_(i+1) proves the quoted ratio bound.

This does not eliminate arbitrary linear combinations of T polynomials,
or structural choices. Those are genuine remaining tasks.

## 5. Fixed-factor finite-state reduction using both boundaries

Let L be a monic integer polynomial with L(0)=1 and no roots on the
unit circle. Let P be a fixed monic real-algebraic divisor of L with
P(0)=1 and set V=L/P. We want C=LH Boolean and Q=VH nonnegative.

There is an effectively computable integer B_L, independent of deg C,
such that every possible integer auxiliary cofactor H satisfies

    |h_j| <= B_L.

Proof. The Laurent expansion 1/L=sum_(j in Z)gamma_j x^j around the
unit circle is absolutely summable. Each root rho of L contributes
an inverse linear factor with coefficient l1 norm

    1 / abs(abs(rho)-1).

Expanding factors on the appropriate side of the unit circle therefore
gives the valid bound

    sum_j |gamma_j| <= product_rho 1/abs(abs(rho)-1),

counting roots with multiplicity. Since H=C/L and 0<=c_j<=1,
|h_j|<=sum|gamma_j|. Certified root isolation gives an effective integer
upper bound B_L.

Write D=deg L. A state records the previous D integer coefficients of H,
each in [-B_L,B_L]. At each step a Boolean choice c_n determines

    h_n=c_n-sum_(r=1)^D L_r h_(n-r).

Reject it if h_n is outside the bound or if

    q_n=sum_(r=0)^(deg V) V_r h_(n-r) < 0.

All signs are decidable exactly in the real algebraic coefficient field.
Start from zero memory and force c_0=1. A later return to zero memory
is precisely a finite valid completion; further zero digits then keep
all coefficients zero. The graph has at most (2B_L+1)^D states.

Thus the question for this FIXED factor is an exact finite reachability
problem, covering all cofactor degrees, not merely a degree cutoff.
A cycle that cannot reach termination is harmless; there is no need to
prove that every infinite path dies.

For P_a use L=N_a; for a general algebraic A use its rational lcm
closure. The unit-circle hypothesis is material. The bound diverges
as roots approach that circle, and the proof does not establish a
uniform finite-state theorem across all parameters or the neutral-root
stratum.

The script checks one non-totally-real example where the hypothesis is
certified exactly: if a^3+3a-1=0, b=5,k=31, then

    N_a=1+3x^10+x^15+3x^31+3x^41+3x^62+x^93

has gcd 1 with its reciprocal, hence no unit-circle roots. No automaton
reachability computation for this example is claimed.

## 6. Remaining theorem to pursue

The next spacing-five target is a uniform finite-completion obstruction:
combine structural-state reduction, monic-factor filtering of isolated
parameters, and joint spectral/positivity certificates (D), or closed
nonterminal state sets in the exact arithmetic graph. The unproved
step is uniform coverage of all admissible parameters and all structural
branches, including cases with noncyclotomic unit-circle roots in the
rational closure. Canonical extinction alone does not supply it.

## External sources and provenance

- Drungilas, Jankauskas, Siurys, *On Littlewood and Newman multiples of
  Borwein polynomials*, arXiv:1609.07295; Math. Comp. 87 (2018), 1523-1541.
  In particular Theorem 18 is a finite remainder-graph criterion for
  restricted-digit multiples when there are no unit-circle roots.
- Idris and Sac-Epee, *Algorithmic aspects of Newman polynomials and
  their divisors*, arXiv:2601.11486v3, 16 July 2026. Distinguishes bounded
  degree searches from closed-reachable-set nonexistence certificates.
  Its cited dataset is Zenodo DOI 10.5281/zenodo.19756361; the deposit
  itself was not independently retrieved in this research pass.
- Chen, Fan, Kolountzakis, Lai, *Weak tiling by unions of non-overlapping
  unit cubes*, arXiv:2609.34852v1, 28 September 2026. The proof of Theorem
  1.2 uses a nonnegative auxiliary kernel and a saturated unit atom.
  Its constant-right-hand-side tiling hypotheses do not hold automatically
  in the unfair-dice problem.
- OpenAI, *Sharp binary-information contraction on the discrete cube*,
  24 September 2026, openai/math, manuscript family 119. The local joining
  discussion explains why information-only induction loses necessary
  compatibility and retains the mean as additional state. We use this
  methodological lesson, not its announced theorem as an input.
- Kenjaev, *The trinomials 1+a x^3+x^k are not unfair factors of 0-1
  polynomials*, GitHub selloriybrendi/zero-one-trinomial-b3, manuscript
  dated 12 October 2026. Its spacing-five outlook distinguishes canonical
  extinction from unresolved deviation-tree control. Its complete
  computational certification suite was not rerun here.
