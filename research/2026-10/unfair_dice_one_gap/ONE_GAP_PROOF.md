# One missing coefficient in a nonnegative factorization

## Status and scope

This note gives a complete algebraic proof of the one-gap case of the unfair 0–1 polynomial conjecture. The proof is uniform in the degrees and the position of the gap. It also proves a local gap-matching proposition for some products with additional gaps. It does not prove the unrestricted conjecture, a full gap-matching theorem, or a theorem for every contiguous block of missing coefficients. No claim of priority in the literature is made.

The exact propagation calculations accompanying this note are supplementary checks, not the proof of the unrestricted-degree statement.

## Theorem

Let A and B be monic polynomials with nonnegative real coefficients. If

    A(z)B(z) = 1+z+...+z^D-z^h,       0<h<D,

then A and B have coefficients in {0,1}, and at least one of A,B is self-reciprocal.

Consequently, the same conclusion holds for each factor of a product of any finite number of monic nonnegative polynomials whose product has exactly one missing coefficient between its constant and leading coefficients. For probability distributions, a sum uniform on an interval with one internal point removed can only arise from factors uniform on their supports; all sums have unique representations.

## 1. Normalization and saturation

The constant-factor case is immediate, so suppose both factors are nonconstant, of degrees m and n, with D=m+n. Write

    A(z)=sum_i a_i z^i,       B(z)=sum_j b_j z^j,
    u_i=a_{m-i},              v_j=b_{n-j}.

All four coefficient arrays are extended by zero outside their respective degree ranges. Thus U=A* and V=B* are the reverse polynomials.

The product has constant coefficient one. Since its coefficients at degrees n and m are at most one, a_0<=1 and b_0<=1. Together with a_0 b_0=1 this gives a_0=b_0=1. Hence

    a_0=a_m=b_0=b_n=u_0=v_0=1,
    0<=a_i,b_j,u_i,v_j<=1.

The coefficients at m and n are saturated by their endpoint terms. Therefore

    a_i v_i=0,       u_i b_i=0,       i>=1.                 (S1)

More generally, every known product a_i b_j=1 exhausts the coefficient c_{i+j}; all other contributions to that coefficient vanish. We will use this saturation principle also when the known unit term is written using reversed coefficients. In particular,

    c_{n+r}=sum_i a_i v_{i-r} <=1,
    c_{m+r}=sum_j u_{j-r} b_j <=1.                         (S2)

All sums are finite with zero extension.

## 2. Mirror-prefix lemma

If c_k=c_{D-k} for 1<=k<=r, then

    a_k=u_k in {0,1},       b_k=v_k in {0,1},       0<=k<=r.

This assertion uses the zero-extended arrays; overlapping endpoint ranges cause no problem.

Proof. Induct on k. The already determined interior contribution

    I_k=sum_{i=1}^{k-1} a_i b_{k-i}

is a nonnegative integer, and the corresponding reversed contribution is the same. Thus

    a_k+b_k=u_k+v_k=c_k-I_k in {0,1}.

If this value is zero, all four coefficients vanish. If it is one, a_k and b_k cannot both be positive: (S1) would force v_k=u_k=0. Hence (a_k,b_k) is either (1,0) or (0,1), and (S1) forces (u_k,v_k) to be the same pair. This proves the lemma.

## 3. The reciprocal-defect budget

Put Q=AV=AB*, with coefficients q_k. Polynomial reversal gives

    QQ*=CC*.

Taking the coefficient of z^D, and evaluating at z=1, yields

    sum q_k^2=sum c_k^2=sum c_k=sum q_k.

There are D ones in C, so

    sum_{k=0}^D (q_k-1)^2=1.                              (E)

If any q_k is zero, its contribution exhausts (E), and every other q coefficient equals one. In particular q_n=1, because

    q_n=sum_i a_i b_i=1+sum_{i>=1} a_i b_i >=1.

Therefore a_i b_i=0 for every i>=1. Induction in

    c_k=a_k+b_k+sum_{i=1}^{k-1}a_i b_{k-i}

then makes both arrays binary: the interior sum is integral, a_k+b_k is zero or one, and a_k b_k=0.

It follows that, in a hypothetical nonbinary factorization, EVERY coefficient of Q is positive.

## 4. The only possible unfair boundary configuration

Reverse both factors if necessary so that h<=D/2. For k<h, both c_k and c_{D-k} are one. The mirror-prefix lemma therefore gives binary identical lower and reversed prefixes.

The zero coefficient at h implies

    a_h=b_h=0,       sum_{i=1}^{h-1}a_i b_{h-i}=0.

Consequently

    q_h=v_h,       q_{D-h}=u_h.

If h=D/2, the reversed coefficient at h is also zero, so u_h=v_h=0 and Section 3 finishes the proof. Otherwise the reversed coefficient at h is one, giving

    u_h=x,       v_h=y,       x+y=1.

If either x or y is zero, Section 3 again finishes the proof. Thus a hypothetical unfair factorization must satisfy

    0<x<1,       0<y<1.                                   (F)

This also forces m,n>=2h+1. Indeed, if m<h then u_h=0; if h<=m<2h then u_h=a_{m-h} is binary by the mirror-prefix lemma; and if m=2h then u_h=a_h=0. Each alternative contradicts (F). The same argument applies to n.

Equal factor degrees would give c_m>=a_m b_0+a_0 b_m=2, which is impossible. Thus m!=n and D>=4h+3. All lower coefficients through 3h+1 other than h are one, and all reversed coefficients through 2h are one. When h=1 the reversed coefficient at depth three is one as well. Thus every coefficient equation used below is within range and avoids the missing coefficient.

## 5. Excluding h=1

Here a_1=b_1=0, u_1=x, v_1=y, x+y=1, and xy>0. The depth-two equations are

    a_2+b_2=1,       u_2+v_2=1-xy>0.

Together with a_2 v_2=u_2 b_2=0, these show that exactly one of a_2,b_2 is one. Exchanging the factors if needed, take

    a_2=1, b_2=0, v_2=0, u_2=1-xy.

The unit term a_2 b_n=1 in c_{n+2}, together with the competing term a_3 b_{n-1}=y a_3, forces a_3=0. The coefficient c_3=1 then gives b_3=1.

The unit term a_m b_3=1 in c_{m+3}, together with a_{m-1}b_4=x b_4, forces b_4=0. The coefficient c_4=1 gives a_4=1.

Also b_3=1 and the saturated coefficient c_m force u_3=0. The reversed depth-three equation is therefore

    v_3+u_2 y=1,
    v_3=1-(1-xy)y=x+xy^2.

But

    c_{n+1} >= a_2 v_1+a_4 v_3
              = y+x+xy^2 = 1+xy^2 >1,

a contradiction. If a forced coefficient has index above its factor degree, the contradiction is already immediate from zero extension; no degree case is omitted.

## 6. Excluding a mixed prefix, h>=2

Since c_1=c_{D-1}=1, exchange the factors so that

    a_1=u_1=1,       b_1=v_1=0.

Suppose some b_r is positive with 1<=r<h, and choose the least such r. Then r>=2, b_r=1, and

    a_i=u_i=1       for 0<=i<r.

Saturation gives

    c_{n+1} >= a_1 b_n+a_{h+1} b_{n-h}
              =1+y a_{h+1},

so a_{h+1}=0. Also

    c_{m+1} >= a_{m-r+1} b_r+a_{m-h} b_{h+1}
              =1+x b_{h+1},

so b_{h+1}=0.

Since a_h=b_h=0, the lower coefficient equation at h+1 reduces to

    I=sum_{i=2}^{h-1}a_i b_{h+1-i}=1.

In the reversed equation at h+1 the same internal sum occurs, together with u_1 v_h=y. Therefore

    c_{D-h-1} >= I+y =1+y>1,

a contradiction. Consequently the only remaining prefix is

    a_0=...=a_{h-1}=u_0=...=u_{h-1}=1,
    b_1=...=b_{h-1}=v_1=...=v_{h-1}=0.                    (P)

## 7. Excluding the pure prefix, h>=2

Assume (P).

### First forced blocks

For each 0<=i<h, the coefficient c_{n+i} contains the unit term a_i b_n and the term y a_{h+i}. Thus

    a_h=...=a_{2h-1}=0.

Since b_1,...,b_h are zero, c_{h+1}=1 gives b_{h+1}=1. For h+2<=k<=2h, the term a_{k-h-1}b_{h+1}=1 exhausts c_k. Thus

    a_{2h}=0,       b_{h+2}=...=b_{2h}=0.

Next, c_{m+h+1} contains a_m b_{h+1}=1 and x b_{2h+1}, so b_{2h+1}=0. The coefficient c_{2h+1}=1 now gives a_{2h+1}=1. We have proved

    a_h=...=a_{2h}=0,       a_{2h+1}=1,
    b_{h+1}=1,
    b_j=0 for 1<=j<=2h+1, j!=h+1.                        (B)

### Reflected coefficient forced to be positive

For each 0<=i<h, c_{n+i} has the unit term a_i b_n and the term a_{2h+1}v_{2h+1-i}. Hence

    v_{h+2}=...=v_{2h+1}=0.

Since b_{h+1}=1, saturation at c_m gives u_{h+1}=0. The reversed equation at h+1 gives

    v_{h+1}+u_1 v_h=1,
    v_{h+1}=1-y=x.

The reversed equation at 2h therefore reads

    u_{2h}+u_h v_h+u_{h-1}v_{h+1}=1,
    u_{2h}=1-xy-x=y^2>0.                                 (R)

Here h>=2 is used in u_1=u_{h-1}=1.

### Final forced zero block and contradiction

For each 0<=ell<h, c_{m+h+1-ell} contains the unit term

    u_ell b_{h+1}=1

and the term

    u_{2h} b_{3h+1-ell}=y^2 b_{3h+1-ell}.

Therefore

    b_{2h+2}=...=b_{3h+1}=0.

Together with (B), the only nonzero B coefficients through 3h+1 are b_0=b_{h+1}=1. Hence

    1=c_{3h+1}=a_{3h+1}+a_{2h}=a_{3h+1}.

Finally

    c_{n+2h+1} >= a_{2h+1}b_n+a_{3h+1}b_{n-h}
                  =1+y>1,

a contradiction. This excludes (F) for every h. Thus at least one of q_h,q_{D-h} vanishes. Equation (E) forces all other twin coefficients to equal one, so

    Q=C or Q=C*.

Section 3 proves that both factors are binary. If Q=C, cancellation in AB*=AB gives B*=B. If Q=C*, cancellation in AB*=A*B* gives A=A*. Thus at least one factor is reciprocal as well.

For a noncentral gap exactly one factor is reciprocal, since a product of two reciprocal polynomials is reciprocal. For a centered gap, Q=C=C*, and both factors are reciprocal.

## 8. A local gap-matching proposition

The exclusion in Sections 5–7 does not use the total number of missing coefficients. It proves the following statement.

Let C=AB be any normalized binary product. Suppose, for some h>=1, that

    c_h=0;
    c_k=1 for 0<=k<=3h+1, k!=h;
    c_{D-k}=1 for 0<=k<=max(2h,3).

All indicated positions are understood to lie in 0,...,D. Then the twin Q=AB* satisfies

    q_h q_{D-h}=0.

Indeed, mirror-prefix induction gives q_h=v_h, q_{D-h}=u_h and u_h+v_h=1. Assuming both positive leads to precisely the contradictions above. Thus this output gap has a corresponding twin gap in the two-element set {h,D-h}.

For a one-gap output, this single twin zero exhausts the defect budget. For a multi-gap output it consumes only one unit. The argument does not supply an injective matching for every output gap, and deleting a matched coefficient need not preserve a nonnegative factorization. Thus a general induction on the gap count has not been proved.

## 9. Degree and boundary audit

- Constant factors are trivial and handled separately.
- Constant coefficients equal one by monicity, binary output, and the product constant coefficient.
- All coefficient arrays are zero extended; forced positive coefficients beyond a factor's degree are contradictions, not unstated existence assumptions.
- A centered gap gives a twin zero immediately.
- A strict reflected split forces m,n>2h. This validates every displayed low and high output index.
- The mirror-prefix argument remains valid even when its two ends overlap.
- Every use of saturation involves distinct summands of the same coefficient.
- The h=1 argument is separate because u_1=x, not one.
- The exact propagation experiment is finite and is not claimed to be a formal proof or an exhaustive verification in product degree.

## 10. Computational and source scope

The accompanying exact propagation code checks all admissible binary prefixes through h=16, modulo exchanging the factors. There are 87 cases including the justified h=1 depth-two branch. All are contradicted with rational symbolic arithmetic and Bernstein-basis sign tests. The proof in Sections 1–7 is independent of this finite range.

The original degree-(7,13) leaf and quartic identities in the earlier audit package were rerun successfully. No additional stored Zhang leaves were mined in this pass. The current repository tree inspected was dzhang314/ZeroOnePolynomials at commit 582cdcc4a17a84531a5bda6ee5ac8d3fc0ff7766; it contains solver source and a data hash manifest, not the full leaf/certificate database in that tree. The published mathematical proof above is not inferred from the reported degree-66 computation.
