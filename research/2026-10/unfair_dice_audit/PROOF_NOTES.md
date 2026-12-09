# Reciprocal-defect audit for the unfair 0–1 polynomial conjecture

## Scope and status

These notes prove an outer-coefficient symmetry criterion, a consequent central range of the one-gap problem, and two independent exact contradictions for the first public degree-(7,13) leaf in David Zhang's computational report. They also give an exact positive nonbinary spectral mate for a binary polynomial with two gaps.

They do not prove the full one-gap theorem or the general unfair conjecture, and they do not reproduce Zhang's full search or certificate database. No claim of priority is made for the structural lemmas.

## 1. Setup and identities

Let A,B be nonconstant nonnegative real polynomials, with degrees m<n, constant and leading coefficients 1. Suppose C=AB has coefficients in {0,1}; put D=m+n. Coefficients outside the degrees of the factors are zero. Write H*(X)=X^deg(H) H(1/X), and Q=AB*.

Then QQ*=CC*. Comparing coefficients of X^D and evaluating at 1 gives

    sum q_k^2 = sum c_k^2 = sum c_k = sum q_k.

If C has G zero coefficients among positions 0,...,D, then

    sum (q_k-1)^2 = G.                                      (GD)

For prescribed binary digits epsilon_k, this has the exact polynomial-ideal form

    sum (q_k-1)^2 - G
      = sum (c_k+epsilon_k-2)(c_k-epsilon_k),
    G = D+1-sum epsilon_k.

This identity holds before imposing c_k=epsilon_k. Its total degree in the factor coefficients is at most four.

The saturated coefficients at degrees m and n give

    a_{m-i} b_i = 0,       a_i b_{n-i} = 0

whenever the relevant term is not the endpoint contribution 1.

Also q_n=1+sum_{i>=1} a_i b_i. Thus q_n=1 implies a_i b_i=0; coefficient induction in C then makes both factors binary. Conversely binary factors with binary product have binary reciprocal twin: equality of two differences a-b=a'-b' gives equality of sums a+b'=a'+b, and unique sum representation forces the two pairs equal. Hence q_n<=1 and the bound q_k<=1 for every k are each equivalent to the conjecture in this setting. The latter is not genuinely stronger.

If Z is the number of zero coefficients of Q, (GD) reads

    G = Z + sum_{q_k>0}(q_k-1)^2.

Consequently a hypothetical unfair one-gap factorization has no zero coefficient in Q.

## 2. Outer-coefficient symmetry criterion

**Theorem.** If

    c_k = c_{D-k}  for 1 <= k <= floor((m-1)/2),

then A and B are binary, and A is reciprocal.

**Proof.** Induct on the layer k. Suppose all opposite coefficient pairs of both factors at depths less than k are equal and binary. For k<=floor((m-1)/2), set

    u=a_k, v=b_k, u'=a_{m-k}, v'=b_{n-k}.

The coefficient equations have the form

    c_k=u+v+I,   c_{D-k}=u'+v'+I,

where I is a nonnegative integer by the induction hypothesis. Thus

    u+v=u'+v' in {0,1}.

The saturated barriers give uv'=u'v=0. If the common sum is zero, all four coefficients vanish. If it is one, u and v cannot both be positive, since that would force u'=v'=0. Thus (u,v) is (1,0) or (0,1), and the primed pair is the same. This completes the induction.

For odd m these pairs cover every coefficient of A. For even m=2r only a_r remains. The degree-m barrier gives a_r b_r=0, and c_r=a_r+b_r+I with integer I gives a_r,b_r in {0,1}. Thus A is binary and reciprocal in either case.

Since A(0)=1 and A,C have integer coefficients, recursively solving AB=C shows every coefficient of B is an integer. Nonnegativity and C being binary give b_j<=1, so B is binary. QED.

## 3. Consequences for one gap

Let C=1+X+...+X^D-X^t, with 0<t<D, and h=min(t,D-t).

If m<=2h, the symmetry criterion applies, so both factors are binary. Indeed C differs from C* first at depth h, unless it is reciprocal outright.

Any unfair example must therefore satisfy

    m>=2h+1, n>=2h+2, D>=4h+3.

In particular, the one-gap theorem is proved for every factorization when D<=4h+2. This includes the central half of possible gap locations, with the indicated integer-boundary improvement.

### Precise remaining configuration

Reverse both factors if necessary so the gap is at t=h<D/2. In an unfair example h<m/2. The layer induction gives binary reciprocal outer coefficients at all depths i<h. At depth h, c_h=0 forces

    a_h=b_h=0, I_h=0,

while c_{D-h}=1 gives

    a_{m-h}=x, b_{n-h}=1-x.

The twin coefficients are q_h=1-x, q_{D-h}=x. Since the twin of an unfair one-gap example has no zero coefficient, 0<x<1. Therefore

    sum_{k != h,D-h}(q_k-1)^2 = 2x(1-x).                    (R)

Moreover q_m>=1+x(1-x). Excluding this remaining configuration, uniformly in m,n,h, is not proved here. Equation (R) is the exact residual energy target; the established lower bound on q_m alone does not contradict it.

## 4. First public hard leaf: two exact proofs

Use variables x=p_1, y=p_3, u=q_1, v=q_2, w=q_3, z=q_5, t=q_9. Number the equations as follows:

    f1=x+u-1                 f7=yz+u-1
    f2=xu+v-1                f8=v+t-1
    f3=xv+y+w-1              f9=xt+w-1
    f4=xw+yu-1              f10=x+yt+z-1
    f5=yv+z-1               f11=x+y-1
    f6=xz+yw-1              f12=y+t-1.

### 4.1 Linear-cofactor identity

The following polynomial identity is exact:

    1 = 2x f1 - 2 f2 + f3 + (2-x) f8 - f9
          + (1-2x) f11 + (2x-2) f12.

Thus these seven equations have no common complex solution. All cofactors are at most linear, and depend on only x.

An equivalent elimination proof uses f1,f8,f11,f12 to get y=u=v=1-x and t=x. Then f2=-x^2, f3=w-x^2, and f9=w+x^2-1. They cannot all vanish.

### 4.2 Reciprocal-defect certificate

A polynomial realization of the full displayed leaf is

    A=1+xX+yX^3+X^7,
    B=1+uX+vX^2+wX^3+zX^5+tX^9+X^11+X^13.

The nonconstant coefficient equations are exactly f1,...,f12. The three prescribed zero positions of AB are 15,17,19. All other prescribed digits are 1.

Impose only the four linear equations f1=f8=f11=f12=0. Thus

    A=1+xX+(1-x)X^3+X^7,
    B=1+(1-x)(X+X^2)+wX^3+zX^5+xX^9+X^11+X^13.

Put Q=AB*, E=sum(q_k-1)^2, F=E-3, r=x(1-x), and

    alpha=2-x(1-x)^2,
    beta=1+2x-x^2,
    K=6x^4-12x^3+13x^2-4x+3.

Direct expansion gives

    F=(3-2r)(w^2+z^2)+2r wz-2 alpha w-2 beta z+K.

Let L=K-(2/5)(alpha^2+beta^2). Completing squares gives

    F=(5/2)(w-2 alpha/5)^2+(5/2)(z-2 beta/5)^2
        +2(x-1/2)^2(w^2+z^2)+2x(1-x)wz+L(x).

The degree-six Bernstein coefficients of L on [0,1], in the basis binom(6,k)x^k(1-x)^(6-k), are

    1, 1/3, 6/25, 9/25, 41/75, 17/15, 14/5.

They are all at least 6/25. Hence for 0<=x<=1 and w,z>=0,

    E >= 3+6/25 = 81/25 > 3.

But the full leaf equations and (GD) require E=3. This independently excludes the leaf through the proposed gap-budget mechanism.

The identity (GD) is quartic. This particular positivity decomposition uses degree six after elimination. Zhang's reported degree bound is a bound on cofactor degree, not total degree, so those numbers must not be conflated.

## 5. Exact two-gap spectral obstruction

Let b be the unique root in (698/1000,699/1000) of

    b^4-14b^2+8b+1=0.

Set a=sqrt(2b), c=sqrt(2b-1), and

    U=1+cX+bX^2+aX^3+X^4,
    V=1-cX+bX^2-aX^3+X^4.

Then 2ac=b^2+1, and UV=1+X^2+X^4+X^8. Consequently

    C=(1+X)UV=1+X+X^2+X^3+X^4+X^5+X^8+X^9

is binary with exactly two gaps. Set Q=(1+X)UV*. Automatically QQ*=CC*.

Write d=a-c, s=2b-ac, and r=3+b^2-4b. The coefficient list of Q is

    [1, 1-d, s-d, s+d(1-b), r+d(1-b),
        r-d(1-b), s-d(1-b), s+d, 1+d, 1].

Exact rational bounds give .55<d<.56, .65<s<.66, .69<r<.70, and 0<d(1-b)<.17. Thus every coefficient exceeds .09, and Q is nonbinary. This proves the failure of the spectral-only rigidity statement even with nonnegative Q and endpoints 1.

It is not an unfair factorization: V has negative coefficients. The example demonstrates why nonnegativity of both original factors cannot be discarded.

## 6. Support barriers are also insufficient, even with one gap

Take S={0,1,4}, T={0,1,2,5,7}. Their sumset is {0,...,11}\{10}; their difference set is every integer from -7 through 4. Sums 4 and 7 each have just their endpoint representation, so the two saturated endpoint support barriers hold.

These supports are not realizable by the required positive weights. If A=1+aX+X^4 and B=1+bX+cX^2+dX^5+X^7, the coefficient at 9 forces d=1 and the coefficient at 5 then forces b=0, contrary to T.

## Verification

Run `python verify_certificates.py` with SymPy installed. The script uses exact polynomial arithmetic and rational interval inequalities only. `verification_output.txt` records the successful run. The structural theorem in Section 2 is proved above, not by finite computational testing.

## Source scope

The public leaf and computation report are David Zhang's MathOverflow answer to “Why do polynomials with coefficients 0,1 like to have only factors with 0,1 coefficients?” The source inspected was dzhang314/ZeroOnePolynomials, default-branch commit 582cdcc4a17a84531a5bda6ee5ac8d3fc0ff7766, especially solver/PositivstellensatzCertificates.jl. The repository README reports verification through degree 45, while the public answer reports degree 66. These notes independently verify the one displayed leaf only.
