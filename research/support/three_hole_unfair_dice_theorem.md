# The unfair-dice conjecture for factors with at most three holes

**Date:** 7 December 2026. **Status:** A research proof with exact finite combinatorial checks. The mathematical cases were independently reviewed within this session. Novelty has not been established. This theorem does not resolve the unrestricted unfair-dice conjecture.

## Theorem

Let $A,B\in\mathbb R_{≥0}[x]$ be monic polynomials whose product has coefficients in $\{0,1\}$. Remove the smallest power of $x$ from $A$, and let $d$ be the greatest common divisor of its positive support exponents. If the support obtained after dividing these exponents by $d$ has at most **three missing internal integers**, then both $A$ and $B$ have coefficients in $\{0,1\}$.

The constant-factor case is immediate. The proof first treats $d=1$; the final reduction handles arbitrary $d$. Here “hole” means a zero coefficient strictly between the constant and leading coefficients. A supported coefficient is strictly positive. “Fractional” means strictly between 0 and 1, and “unit” means equal to 1.

The proof has four support cases: at most two holes; three isolated holes; three consecutive holes; and one adjacent pair with a separated third hole. The third case follows from the two-run lemma. The only external mathematical input is Ghidelli's established degree-five support $\{0,2,5\}$ theorem, used in one small boundary case. All other reasoning and the exact finite verification rules are given below.

## 1. Normalization and elementary lemmas

Remove monomial factors from both polynomials. Their constant coefficients multiply to 1. Each constant coefficient is at most 1, because it contributes to the product coefficient obtained by multiplying it by the other factor's leading coefficient 1. Hence both constant coefficients equal 1. The same leading-term argument bounds every coefficient of either factor by 1.

Write $m=\deg A$, $n=\deg B$, and extend all coefficient sequences by zero. Thus $a_0=a_m=b_0=b_n=1$ and $0\le a_i,b_j\le1$. If $A$ is integral, ascending coefficient division from $b_0=1$ makes $B$ integral; the bounds then make both polynomials Boolean.

**First fractional index.** If $f$ is the first fractional index of $A$, recursion makes all earlier coefficients of $B$ integral. In degree $f$, the product coefficient is $a_f+b_f$ plus a nonnegative integer. Since $0<a_f<1$, Booleanity forces that integer to be zero and $b_f=1-a_f>0$. The degree-$m$ product coefficient already contains $a_m b_0=1$; its additional term $a_{m-f}b_f$ forces $a_{m-f}=0$.

**Last fractional index.** Reverse both factors. If $e$ is the last fractional index of $A$, the preceding lemma applied to the reversed pair gives $a_{m-e}=0$. Thus the first and last fractional indices belong to the reflected hole set $m-H$. In particular, symmetric support implies fairness.

**Leading-anchor zeros.** In degree $m$, the product already contains 1. Therefore $b_{m-i}=0$ for every supported $i<m$. Among $b_1,\ldots,b_m$, only indices in $m-H$ can be nonzero.

**General unit anchors.** If $a_u=1$, then $b_{u-s}=0$ whenever $s<u$ is supported. Likewise, if the reversed cofactor has $b_d^*>0$, there cannot be a pair $a_i=1$, $a_{i+d}>0$: the reversed product coefficient in degree $m-i$ would contain $1+a_{i+d}b_d^*>1$.

**Adjacent-unit consequence.** If $a_i=1$, $a_{i+1}>0$, and $a_{m-1}>0$, then $a_{m-1}=1$. Otherwise the reversed cofactor has $b_1^*=1-a_{m-1}>0$, contradicting the preceding unit anchor. More generally a unit pair at distance $d$ rules out $m-d$ as the last fractional index.

## 2. Two general support lemmas

### Two support runs


A support consisting of at most two intervals is fair, regardless of the length of the intervening gap. An interval alone is symmetric, so it suffices to consider two nonempty separated runs.

Write the support as [0,t] union [w,m], with t<w, allowing the gap to be empty. Reverse if necessary so the first run is at least as long as the last: t+1>=m-w+1. The reflection of the last run is contained in the first run. By the last-fraction lemma, all supported coefficients in [w,m] equal one.

The unit coefficient a_w forces b_{w-i}=0 for i=0,...,t. In particular b_j=0 for w-t<=j<w. Let U be the truncation of A to [0,t], and H the truncation of B to degrees below w-t. Their product agrees with AB below w and has degree at most w-1, so UH is Boolean. Both constant coefficients are one and their leading coefficients are positive and at most one; their leading product coefficient equals one, so both are monic. The support of U is an interval and hence symmetric, so U is Boolean by the first- and last-fraction lemmas. The discarded tail is already integral; therefore A is Boolean.


### Final unit blocks and bounded gaps

Suppose $a_{m-h},\ldots,a_m$ are all 1 and there are no $h+1$ consecutive holes. Then $A$ is Boolean. For if $b_j>0$ with $1\le j\le m$, put $t=m-j$. If $t\le h$, then $a_j=1$, and its degree-$j$ anchor rules out $b_j>0$. If $t>h$, the $h+1$ final unit anchors force
$$
 a_t=a_{t-1}=\cdots=a_{t-h}=0,
$$
a forbidden hole run. Hence $b_1=\cdots=b_m=0$, so the product coefficients through degree $m$ are exactly those of $A$, proving the claim.

A useful sufficient condition is that the first and last support runs each contain at least $h+1$ indices and the longest hole run has length at most $h$. The last-fraction lemma then forces the final $h+1$ supported coefficients to be units. This proves fairness for arbitrarily many holes under this endpoint condition. In particular, isolated holes are harmless when both endpoint-adjacent coefficients are supported.

## 3. At most two holes

Zero holes, one hole, and two adjacent holes follow from the two-run lemma. It remains to consider two separated holes.

### Two separated holes away from the endpoints


Let the holes be h<k with k>=h+2, h>=2, and k<=m-2. By the extremal fractional-index lemmas, a_{m-1}=1: its reflected index 1 is supported, and no larger fractional index is possible.

Set u=m-k and v=m-h. The leading-anchor lemma says that among 1,...,m only b_u and b_v can be nonzero. The unit coefficient a_{m-1} forces

    b_u a_{k-1}=0,    b_v a_{h-1}=0.

Both other factors are positive: k-1 is not a hole because the holes are separated, and h-1 is not a hole because h>=2. Thus b_u=b_v=0. All positive-degree coefficients of B through degree m vanish, so the first m+1 product coefficients equal the coefficients of A. Hence A is Boolean.

### Two holes with one adjacent to an endpoint

Reverse if necessary and write the holes as {1,k}, where 3<=k<=m-1. The case k=m-1 has symmetric support, so assume k<=m-2. Put u=m-k and v=m-1.

Only b_u,b_v can be nonzero among b_1,...,b_m. If any fractional coefficient of A exists, its first index is at least u. Thus every supported a_i with i<u equals one.

It suffices to produce any adjacent supported pair a_i=1,a_{i+1}>0. The adjacent-unit lemma then gives a_{m-1}=1. Its product coefficient forces b_v=0 and b_u a_{k-1}=0; since k>=3, a_{k-1}>0, so b_u=0. As above, this proves that A is Boolean.

The required adjacent pair is obtained as follows.

- If k>=4 and u>=3, use i=2: a_2=1 and a_3>0.
- If k=3 and u>=5, use i=4: a_4=1 and a_5>0.
- If u=2 and k>=5, the degree-3 product equation gives a_3=1 (b_1=b_3=0 and a_1=0). Since a_4>0, use i=3.

Only four small pairs remain: (m,k)=(5,3),(6,3),(7,3),(6,4).

#### (m,k)=(6,3)

The reflected holes are 3 and 5, but 3 itself is absent from the support. Hence the only possible fractional index of A is 5. In particular a_4=1, and a_5>0, giving the required pair.

#### (m,k)=(7,3)

The only possibly nonzero coefficients of B below degree 7 are b_4 and b_6. Thus the degree-5 product coefficient is a_5, so a_5=1. Since a_6>0, this gives the required pair.

#### (m,k)=(6,4)

Only b_2,b_5 can be nonzero below degree 6. The degree-2 equation gives a_2+b_2=1, and the degree-3 equation gives a_3=1. In degree 4 the product coefficient equals a_2b_2=a_2(1-a_2). Since a_2>0, Booleanity forces a_2=1. The pair a_2=1,a_3>0 finishes.

#### (m,k)=(5,3)

Here A=1+a x^2+b x^4+x^5 with a,b>0. Reverse it to P=1+b x+a x^3+x^5 and write Q for the reversed cofactor.

If 0<b<1, the first two cofactor coefficients are q_1=1-b and q_2=1-b+b^2>0. But the degree-5 product coefficient already contains the leading term 1 and also contains a q_2>0, a contradiction. Hence b=1.

Then q_1=0, and the degree-5 anchor gives q_2=0. If 0<a<1, degree 3 gives q_3=1-a, and degree 4 gives q_4=a>0. The degree-5 anchor also forces q_4=0, a contradiction. Thus a=b=1.

This exhausts the cases with at most two holes.


## 4. Three isolated holes

### Large degrees: m>=12


#### Neither endpoint-adjacent index is missing

If 1,m-1 are both supported, the last-fraction lemma forces a_{m-1}=1. The two unit anchors m and m-1 force any b_j>0, j<=m, to correspond to two consecutive holes (or to a_0=0 near the upper endpoint). This contradicts isolatedness. Hence A is Boolean.

#### Both endpoint-adjacent indices are missing

Write H={1,k,m-1}. If 2k=m, reflection preserves the whole support and fairness follows immediately. Otherwise the only supported reflected hole is u=m-k. Thus either A is already Boolean or its only fractional coefficient is a_u. Reverse if needed so 2<=u<=m/2, so k=m-u>=m/2.

If u+2 is supported, it is a unit coefficient different from u, and a_2>0. Since b_u=1-a_u>0, the unit anchor at u+2 is contradicted by a_2b_u>0. The only possible missing index u+2 is k: equality with m-1 is impossible for m>=12. If u+2=k, then m=2u+2 and u>=5. Now u+3 is supported and a_{u+3}=1, while a_3>0, giving the same contradiction.

#### Exactly one endpoint-adjacent index is missing

Reverse so H={1,k,l}, where 3<=k<l<=m-2 and l-k>=2. Put u=m-l, v=m-k, w=m-1. Only b_u,b_v,b_w can be nonzero through degree m. Every supported a_i with i<u equals one.

It suffices to find a supported adjacent pair a_i=1,a_{i+1}>0. The adjacent-unit lemma then gives a_{m-1}=1, and the two final unit anchors exclude all positive b_j through degree m because the holes are isolated.

Here are all cases, using m>=12.

- If u>=3 and k>=4, use i=2.
- If k=3, u>=5, and l>=6, use i=4.
- If k=3 and l=5, then u=m-5>=7; use i=6.
- If k=3 and u is 3 or4, then l=m-u>=8. In degree i=u+1, the only possible other low-degree cofactor contribution is b_u a_1=0, so a_i=1. The next index i+1<=6 is supported.
- If u=2 and k>=5, degree3 gives a_3=1, and index4 is supported.
- If u=2 and k=3, degree5 gives a_5=1, and index6 is supported (l=m-2>=10).
- If u=2 and k=4, degree2 gives b_2=1-a_2, while degree4 of the product equals a_2b_2=a_2(1-a_2). Booleanity and a_2>0 force a_2=1. Use i=2, since index3 is supported.

This exhausts the isolated-three-hole cases for m>=12.

### Exact finite reduction for m<=11

There are exactly 126 isolated three-hole supports of degree6 through 11; lower degree admits no such support. The exact verifier verify_three_isolated_holes.py and the saved three_isolated_holes_finite_certificate.json perform the following elementary closure.

For a support S and a set U of coefficients already proved to equal one, initialize U={0,m}. Every positive index in

    Z={u-s:u in U,s in S,u>s}

is a forced zero coefficient of B, by the unit-anchor argument. If i is supported and every positive difference i-s, s in S, s<i, lies in Z, the product coefficient in degree i is precisely a_i, so a_i=1. Apply the same rule after reversing both factors, and repeat. Every deduction is checked against its current unit set in a separate replay pass.

For 116 supports the closure proves every supported coefficient is one. The remaining 10 supports comprise exactly five reversal classes:

    (m,H)=(7,{1,3,5}), (7,{1,3,6}), (8,{1,3,6}),
          (9,{1,4,7}), (10,{1,3,6}).

The following explicit arguments settle them.

#### Degree7, holes {1,3,5}

Write A=1+a x^2+b x^4+c x^6+x^7 with a,b,c>0. Reverse to P=1+c x+b x^3+a x^5+x^7 and cofactor Q. Its leading anchor forces q_2=q_4=q_6=0.

If c is fractional, q_1=1-c and q_2=1-c+c^2>0, contradiction. Thus c=1 and q_1=0. If b is fractional, degrees3,4 give q_3=1-b and q_4=b>0, contradiction. Thus b=1 and q_3=0. If a is fractional, degrees5,6 give q_5=1-a and q_6=a>0, contradiction. Hence a=b=c=1.

#### Degree7, holes {1,3,6}

The only supported reflected hole is4, so the only possible fractional coefficient is a_4. In that case the first fractional coefficient of the reversed cofactor occurs at degree3 and is positive. But a_2=a_5=1: in the reversed product, the unit coefficient corresponding to a_2 receives a positive extra contribution from a_5 times that degree3 cofactor coefficient. Contradiction.

#### Degree8, holes {1,3,6}

Only b_2,b_5,b_7 may be nonzero below degree9. Put a=a_2. Degree2 gives b_2=1-a. Degree4 gives a_4=1-a+a^2. Degree6, a hole, therefore has product coefficient a_4(1-a). If a is fractional, this lies strictly between zero and one. Hence a=1, b_2=0, and a_4=1.

Since a_5>0, the adjacent-unit lemma with i=4 gives a_7=1. Its unit anchor kills b_5 through a_2b_5 and also kills b_7. All low cofactor entries vanish, proving fairness.

#### Degree9, holes {1,4,7}

Only b_2,b_5,b_8 may be nonzero through degree9. Degree3 gives a_3=1. Degree2 gives b_2=1-a_2, and degree4 equals a_2(1-a_2), forcing a_2=1,b_2=0. The adjacent-unit pair at 2,3 forces a_8=1. Its anchor kills b_5 via a_3b_5 and kills b_8. Again A is Boolean.

#### Degree10, holes {1,3,6}

Only b_4,b_7,b_9 may be nonzero through degree10. The first fractional-index lemma gives a_2=1. Degree5 gives a_5=1. Degree4 gives b_4=1-a_4, while degree6 equals a_2b_4=b_4. Since a_4>0 and b_4<1, Booleanity forces b_4=0,a_4=1. The adjacent-unit pair at 4,5 gives a_9=1. Its anchor kills b_7 via a_2b_7 and also kills b_9. This proves fairness.

Together with the exact unit-propagation certificates, these arguments complete the finite range.


## 5. Three holes with an interior adjacent pair

Assume the three holes consist of an adjacent pair and a separated singleton, and that neither 1 nor m-1 is missing. Three consecutive holes have already been covered by the two-run lemma.

If all support gaps have length<=2 and indices0,1,2,m-2,m-1,m are supported, the last-fraction reflection lemma forces the last three coefficients to be one and settles the factorization. We need only consider a hole at2 or m-2. Reverse to put a hole at2.

Since the holes comprise an adjacent pair and a separated singleton, the remaining forms are H={2,3,k}, k>=5, or H={2,k,k+1}, k>=4. All holes lie at most m-2.

### Reduction to one cofactor coefficient

Because a_1,a_{m-1}>0, the first/last-fraction reflection lemmas force a_1=a_{m-1}=1. The leading anchors at m and m-1 imply that b_j can be nonzero for 1<=j<=m only if both m-j and m-1-j are holes. Consequently there is just one possible nonzero cofactor index

    u=m-(the larger member of the adjacent hole pair).

Put t=b_u. If t is zero or one, the coefficient recurrence makes all a_i integral through degree m. Thus in an unfair factorization necessarily0<t<1, u is supported, a_u=1-t, and all supported a_i with i<u equal one. Throughout i<=m we have

    a_i+t a_{i-u}=c_i in {0,1}.

We also use this immediate translated-unit obstruction: if the reversed cofactor has b^*_d>0, then no pair a_i=1,a_{i+d}>0 can occur. Their contributions to degree m-i of the reversed product would exceed one.

### H={2,3,k}

Here u=m-3 and5<=k<=m-2. In degree m-2, the product coefficient is

    a_{m-2}+t a_1=a_{m-2}+t.

If k=m-2, then a_{m-2}=0 and this coefficient is strictly between zero and one, impossible. Otherwise a_{m-2}=1-t is fractional. The next two coefficients a_{m-1},a_m are one, so the reversed cofactor has b^*_2=t>0.

If m>=8 and k!=6, use a_4=1 (because4<u and4 is supported) and a_6>0. This contradicts the translated-unit obstruction with d=2. If k=6, the already excluded case k=m-2 removes m=8, so m>=9; now a_5=1 and a_7>0 give the contradiction. The only smaller possible degree is m=7,k=5=m-2, already excluded.

### H={2,k,k+1}

Here u=m-k-1>=2. If u=2, then u is a hole, impossible under 0<t<1. Otherwise u>=3 and k+1<=m-3, so m-2 is supported. Its coefficient satisfies

    a_{m-2}=1-t a_{k-1}.

The factor a_{k-1}>0 because k>=4 and the holes are2,k,k+1. Hence a_{m-2} is fractional, and the reversed cofactor has b^*_2=t a_{k-1}>0. But a_1=1 and a_3>0 contradict the translated-unit obstruction with d=2.

This completes every interior adjacent-pair case, in every degree, without finite computation.

## 6. Three holes with an adjacent pair at the boundary

After reversal, all remaining configurations are H={1,2,k}, k>=4, or H={1,k,k+1}, k>=3. The general unit-distance and final-unit-block lemmas above will be used throughout.

### Family I: H={1,2,k}, m>=10


Put u=m-k, so T={u,m-2,m-1}.

- If k>=6 and u>=4, a_3=1 because the first fractional index is at least u. Since a_4,a_5>0, the unit-distance test excludes both final fractional positions. The final three positions are supported, so the final-unit-block argument applies.
- If k=4, then u>=6. Use a_5=1 and a_6,a_7>0 in the same way.
- If k=5, then u>=5 and a_3=a_4=1. Use the pairs (3,4) and (4,6), at distances 1 and 2 respectively, to exclude both final fractional positions. Apply the final-unit-block argument.
- If u=1, the only supported index in T is m-2, so it is the only possible fractional index. The unit a_3=1 and positive a_5 contradict that possible last fractional position by the distance-two test.
- If u=2, the only supported index in T is m-1. The unit a_3=1 and positive a_4 rule it out by the distance-one test.
- If u=3, the degree-four product coefficient is just a_4: b_4=0 and the only possible smaller positive b-index is 3, multiplied by a_1=0. Hence a_4=1. Since k=m-3>=7, a_5,a_6>0. The final three supported positions are units, so the unit-block argument applies.

These cases exhaust Family I for m>=10.

### Family II: H={1,k,k+1}, m>=10

Put v=m-k-1, so T={v,v+1,m-1}.

- If k>=5 and v>=3, then a_2=1 and a_3,a_4>0. Exclude the two final fractional positions and apply the final-unit-block argument.
- If k=4, then v=m-5>=5, so a_2=a_3=1. The adjacent pair makes a_{m-1}=1. That unit anchor kills b_{v+1}, since a_{m-1-(v+1)}=a_3>0. The degree-(v+1) coefficient is then a_{v+1}: the only other possible contribution is a_1 b_v=0. Hence a_{m-4}=1. The distance-two pair a_{m-4}=1, a_{m-2}>0 excludes the last remaining final fractional position. Apply the final-unit-block argument.
- If v=1, reverse to Family I with holes {1,2,m-1}.
- If v=2, the holes of A* are {2,3,m-1}, so the degree-four product coefficient for the reversed pair is a*_4: the only possible lower cofactor index is 1, multiplied by a*_3=0. Hence a_{m-4}=1. This anchor kills b_2 and b_3 because a_{m-6},a_{m-7}>0. The original allowed cofactor indices were {2,3,m-1}. Consequently a_2=1, and the pair a_2=1,a_3>0 makes a_{m-1}=1, which kills b_{m-1}. All b_1,...,b_m vanish, proving fairness.

For k=3 there is an admissible cut valid already for every m>=7. The reversed support is [0,m-5] union {m-2,m}. The two tail coefficients are units because their reflections 2 and 0 are supported, so the last-fraction test excludes fractional tail coefficients. Their anchors force the cofactor coefficients in [3,m-3] to vanish. Truncate the first factor to [0,m-5] and the cofactor to [0,2]. Their product is Boolean, because it has degree at most m-3<m-2 and agrees with the original product there. Its leading coefficient is one. Each truncated factor has positive leading coefficient at most one, so both leading coefficients equal one and the truncated factors are monic; the first has interval support and is Boolean by support symmetry. The tail was already integral. Thus A is Boolean.

### Small degrees: exact finite cover

All boundary supports with m<=9 are handled by the elementary forward/reverse unit-closure rule except the following classes (and their reversals):

    m=5: H={1,2,4};
    m=6: H={1,2,4}, {1,2,5}, {1,3,4};
    m=7: H={1,2,4}, {1,4,5}, {1,3,4};
    m=8: H={1,2,5}, {1,3,4};
    m=9: H={1,3,4}.

The k=3 cut above covers H={1,3,4} for m>=7. The exact finite list is checked in verify_three_holes_boundary.py; the closure rule is justified there and uses no numerical approximation.

#### m=5, H={1,2,4}

The support is {0,3,5}; reverse to {0,2,5} and apply Ghidelli, arXiv:2209.09843, Theorem 1.2. This established special case is the only analytic input to the three-hole result.

#### m=6, H={1,2,4}

The only possible fractional index is 5, so A=1+x^3+a x^5+x^6. Reverse to P=1+a x+x^3+x^6. If 0<a<1, the first two cofactor coefficients are 1-a and 1-a+a^2>0. The unit coefficient at x^3 then gives a product coefficient at least 1+a(1-a+a^2)>1, impossible.

#### m=6, H={1,2,5}

Only index 4 can be fractional, so reverse to P=1+a x^2+x^3+x^6. If 0<a<1, q_1=0 by the x^3 unit anchor; q_2=1-a; and q_4=1-a+a^2>0. The x^6 unit anchor contains 1+a q_4>1, impossible.

#### m=6, H={1,3,4}

Reverse A=1+a x^2+b x^5+x^6 to P=1+b x+a x^4+x^6. The x^6 anchor forces q_2=q_5=0. If b<1, the degree-two recurrence gives q_2=1-b+b^2>0, impossible; hence b=1 and q_1=0. The degree-three coefficient makes q_3 integral. If a<1, degree four forces q_3=0 and q_4=1-a, and degree five gives q_5=a>0, impossible. Thus a=b=1.

#### m=7, H={1,2,4}

Write A=1+a x^3+b x^5+c x^6+x^7, with a,b,c>0, and reverse to P=1+c x+b x^2+a x^4+x^7. Its x^7 anchor forces q_3=0. Suppose c<1. Then q_1=1-c>0 and q_2+b=1-c q_1<1. The degree-three product coefficient is c q_2+b q_1, strictly between 0 and q_2+b<1, impossible. Hence c=1, q_1=0. Degree two gives q_2+b=1, and degree three, since q_3=0, makes q_2 integral. As b>0, q_2=0 and b=1. The final three coefficients of the original A are now units, so the unit-block argument proves a=1.

#### m=7, H={1,4,5}

Write A=1+a x^2+b x^3+c x^6+x^7, and reverse to P=1+c x+b x^4+a x^5+x^7. The x^7 anchor forces q_2=0. If c<1, q_2=1-c+c^2>0, impossible; hence c=1. In the original pair, the x^6 and x^7 unit anchors force b_1=b_3=b_4=0. The degree-three product coefficient is therefore b, so b=1. Degree two gives b_2=1-a, and degree four gives the Boolean number a(1-a). Since a>0 this forces a=1.

#### m=8, H={1,2,5}

Write A=1+a x^3+b x^4+c x^6+d x^7+x^8. The leading anchor permits only cofactor indices 3,6,7 below degree 8, so the degree-four product coefficient is b, giving b=1. Reverse to P=1+d x+c x^2+x^4+a x^5+x^8. The x^8 anchor forces q_3=q_4=0. The x^4 unit anchor then forces q_2=0 since c>0. If d<1, q_1=1-d>0 and the degree-three coefficient is c q_1, strictly between 0 and 1, impossible. Thus d=1 and q_1=0; degree two then gives c=1. The final three original coefficients are units, and the unit-block argument proves fairness.

This completes both boundary families for every degree.

## 7. Division by a common exponent divisor

Suppose the normalized polynomial has $A(x)=F(x^d)$, and define
$$
 H(y)=\sum_{j\ge0} b_{dj}y^j.
$$
Then $F(y)H(y)$ is obtained by extracting the coefficients of $AB$ at degrees divisible by $d$, so it is a nonzero Boolean polynomial. Both constant coefficients are 1. The leading coefficient of $H$ is 1 because $F$ is monic and the leading coefficient of $FH$ is 1. Thus the proved theorem applies to $F,H$, giving Booleanity of $F$ and hence of $A$. The ascending recursion for the original product then makes $B$ Boolean. Restoring removed monomial factors does not change this conclusion.

## 8. Exact finite verification and external input

The mathematical finite-check rule is the following. If $S$ is the support and $U\subseteq S$ is the set of indices already known to have unit coefficients, every index in
$$
 Z=\{u-s:u\in U,\ s\in S,\ u>s\}
$$
is a zero coefficient of the cofactor. If all positive differences $i-s$, for supported $s<i$, lie in $Z$, then the degree-$i$ product coefficient is exactly $a_i$, proving $a_i=1$. Start with $U=\{0,m\}$, apply this rule in both orientations, and repeat. A failure to deduce a unit makes no assertion about existence; every such remaining support is handled explicitly above.

Run the following from a directory containing the scripts and accompanying certificate:

```bash
python verify_three_isolated_holes.py
python verify_three_holes_boundary.py
```

The isolated-hole verifier checks 126 supports of degrees 6 through 11, proves 116 by unit closure, and verifies that the remaining ten are exactly the five reversal classes settled above. It also replays every saved unit deduction separately. Its saved certificate is `three_isolated_holes_finite_certificate.json`. The boundary verifier checks all 30 boundary supports of degrees at most 9, accepting only unit closure or the explicitly proved small cases. Both procedures use exact integer combinatorics and no numerical approximation. The trace verifier compares the saved file with the replayed trace. Only the explicit --generate option rewrites it.

The single imported result is the fairness theorem for support $\{0,2,5\}$ in Luca Ghidelli, [*Progress on the unfair 0–1-polynomials conjecture using linear recurrences and numerical analysis*](https://arxiv.org/abs/2209.09843), Theorem 1.2. The degree-five support $\{0,3,5\}$ case above is its reciprocal. Thus this note is self-contained apart from that explicitly identified established theorem.

These arguments develop the elementary support and reflection approach in the unfair-polynomial literature, including Kevin G. Hare's [*Computational progress on the unfair 0–1 polynomial Conjecture*](https://arxiv.org/abs/2307.07363), the symmetric-support results of [Hasanbegović](https://arxiv.org/abs/2611.14596), and Yi Yu's [iterated support-cut criterion](https://aixiv.online/abs/2612.01977). This note makes no claim that every component or the consolidated three-hole statement is new. The general unfair-dice conjecture remains outside its scope.
