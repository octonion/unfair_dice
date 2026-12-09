# Uniform late-seed obstructions for spacing-five unfair factors

Research checkpoint — 14 October 2026

## Status

This note proves, with exact computer-assisted certificates, uniform finite-completion obstructions for three explicitly specified prefixes of the recurrence

\[
q_n+a q_{n-5}+q_{n-k}=c_n\in\{0,1\},\qquad q_n=0\quad(n<0).
\]

The result holds for every integer \(k>25\) with \(5\nmid k\), with no bound on the degree of the putative Boolean product or its nonnegative cofactor. It yields an early-seed reduction for every hypothetical counterexample. It does **not** prove the entire spacing-five unfair-dice conjecture: later continuations after genuinely early seeds remain to be controlled uniformly.

The file `verify_spacing5.py` recomputes the certificates using exact Python integer/rational arithmetic and SymPy polynomial gcd, factorization, and real-root counting. It uses no floating-point sign decisions and no saved certificate as an input. The JSON records a run, not an assumed oracle. This is not a Lean formalization.

## 1. Normalization and arithmetic restrictions

Let
\[
P_a=1+a x^5+x^k,\qquad 0<a<1,
\]
and suppose \(C=P_aQ\), where \(C\) is Boolean and \(Q\ne0\) has nonnegative real coefficients. Remove a common initial power of \(x\) from \(Q,C\). Then \(c_0=q_0=1\), the leading coefficient of \(Q\) is one, and \(0\le q_n\le1\).

For \(k>10\), nonnegativity forces
\[
q_5=1-a,\quad q_{10}=1-a+a^2,\quad q_k=q_{k-5}=0,
\]
\[
q_{k+5}=a,\qquad q_{k+10}=a(1-2a).
\]
Indeed, \(c_k=q_k+a q_{k-5}+1\le1\) gives both zeros; the remaining formulas follow from the forced positive predecessor sums. Hence \(a\le1/2\).

Every root of \(P_a\) is a root of the monic integer polynomial \(C\), so it is an algebraic integer. Thus \(a\) is an algebraic integer. In particular \(a\ne1/2\). The recurrence gives \(q_n\in\mathbb Z[a]\).

### Totally-real obstruction

If \(K=\mathbb Q(a)\) is totally real, no such factorization exists. To prove this directly, put \(U=P_aQ^*\), with coefficient vector \((u_i)\). Then
\[
UU^*=CC^*,\quad \sum_i u_i=\sum_i u_i^2=C(1).
\]
Every \(u_i\) is an algebraic integer in \(K\). For any algebraic integer \(u\in K\), the nonzero algebraic integer \(2u-1\) has nonzero integral norm; the arithmetic–geometric mean inequality applied to its squared real conjugates yields
\[
\frac1{[K:\mathbb Q]}\operatorname{Tr}_{K/\mathbb Q}(u^2-u)\ge0.
\]
Equality forces every conjugate of \(2u-1\) to have absolute value one, hence \(u\in\{0,1\}\). Taking traces of \(\sum_i(u_i^2-u_i)=0\) therefore makes every \(u_i\) Boolean. But, writing \(M=\deg Q\),
\[
u_M=1+a q_5+q_k=1+a(1-a)>1,
\]
a contradiction. In particular a parameter of degree at most two is impossible.

These arithmetic facts are needed in the bounded-degree portion of the certificates; they are not assumptions about arbitrary infinite nonnegative power-series factorizations.

## 2. Three reference streams

All streams below have Boolean coefficients as formal power series. Define
\[
R_0=\frac{1+x^k+x^{2k+5}+x^{3k+5}+x^{4k+5}}{1-x^5},
\]
\[
R_2=\frac{1+x^k+x^{2k}+x^{3k}+x^{4k+5}}{1-x^5},
\]
\[
R_3=\frac{1+x^k+x^{2k+5}+x^{3k}+x^{4k}-x^{4k+5}+x^{4k+10}}{1-x^5}.
\]
The last numerator has a negative term, but its residue-four part is
\[
\frac{x^{4k}-x^{4k+5}+x^{4k+10}}{1-x^5}
=x^{4k}+\frac{x^{4k+10}}{1-x^5}.
\]
Thus that residue has a one at \(4k\), a zero at \(4k+5\), and ones thereafter. All other displayed residue classes are disjoint because \(5\nmid k\).

Let \(q_n^{(i)}=[x^n]R_i/P_a\).

### Theorem 1: uniform finite-prefix obstructions

For every \(k>25\), \(5\nmid k\), no Boolean polynomial \(C\) with \(C/P_a\ge0\) can satisfy any of the following conditions:

1. \(c_n=[x^n]R_0\) for every \(0\le n\le3k\).
2. \(c_n=[x^n]R_2\) for every \(0\le n\le2k\).
3. \(c_n=[x^n]R_3\) for every \(0\le n\le3k\).

There is no restriction on subsequent Boolean digits or on the degree of \(C\).

The proof consists of the elementary nonescape lemmas in Section 3, the uniform rational certificates in Section 5, and the exact arithmetic certificates for \(26\le k\le100\) in Section 6.

For the paired prefix, one can sharpen the parameter range to \(0<a\le1/3\). Since \(a\ne1/2\), the coefficients forced after \(q_{2k}=1\) are
\[
q_{2k+5}=1-2a,\quad q_{2k+10}=1-2a+4a^2,
\]
\[
q_{3k}=0,\quad q_{3k+5}=2a,\quad q_{3k+10}=2a(1-3a).
\]
All forcing assertions here follow from positive predecessor sums when \(0<a<1/2\). Consequently a finite completion requires \(a\le1/3\), even though these coefficients occur after the prescribed prefix.

## 3. Why an eventual negative reference coefficient can now exclude all continuations

### 3.1 First deviation at a one-bit

Suppose a putative nonnegative path first differs from a reference stream at \(n\), where the reference digit is one. The changed digit must be zero. Nonnegativity then forces
\[
q_{n-5}=q_{n-k}=0.
\]
The reference coefficient at \(n\) is consequently exactly one. Therefore a strict inequality
\[
q_n^{\rm ref}<1
\]
prevents that deviation. A strict negative reference coefficient then gives a contradiction once every earlier possible deviation has been excluded.

This is the essential distinction from merely checking that a chosen reference stream becomes negative.

### 3.2 Unit birth in residue four

Suppose a first deviation creates a coefficient \(q_d=1\), where \(d\equiv4k\pmod5\), and all earlier coefficients of that residue are zero. Up to \(d+k-5\), the residue-zero chain receives no contribution from the residue-four chain. Hence
\[
q_{d+k-5}=1-a+a^2-\cdots+(-a)^{(d+k-5)/5}>0.
\]
At \(d+k\), regardless of the later digits,
\[
q_{d+k}\le1-a q_{d+k-5}-q_d<0.
\]
Thus such a new unit cannot occur in a nonnegative completion.

For \(R_0\), all zero digits after the prescribed prefix lie in this situation. For \(R_3\), this includes the deliberately skipped digit \(4k+5\): the reference coefficients \(q_{4k}\) and \(q_{3k+5}\) are both identically zero, and no earlier residue-four coefficient is positive.

### 3.3 Paired residue-three unit birth

For the paired prefix, a zero digit in residue three before \(3k\) could be changed to one. This would create the first unit \(q_d=1\) in that residue. Until \(3k\), the residue-three chain has no incoming contribution from residue two, whose first positive coefficient is the prescribed unit \(q_{2k}=1\). Thus \(q_{3k-5}>0\), and
\[
q_{3k}\le1-a q_{3k-5}-q_{2k}<0.
\]
All remaining zero-bit alternatives after the paired prefix are covered by Section 3.2.

These two lemmas eliminate zero-to-one deviations. The numerical-looking part of the certificate only needs to eliminate one-to-zero deviations, and it does so with exact inequalities.

## 4. Exact coefficient formula

Write a reference stream in the form
\[
R(x)=\frac{\sum_{(u,v,\epsilon)\in\mathcal A}\epsilon x^{uk+5v}}{1-x^5},
\qquad \epsilon\in\{-1,1\}.
\]
For the three streams the triples are listed explicitly in the Python source. Define
\[
T_L^{(p)}(a)=\sum_{i=0}^L(-a)^i\binom{p+i}{p},\qquad T_L^{(p)}=0\quad(L<0).
\]
Expanding
\[
\frac1{P_a(x)}=\sum_{p\ge0}\frac{(-1)^p x^{pk}}{(1+a x^5)^{p+1}}
\]
gives
\[
q_n=\sum_{p\ge0}\sum_{(u,v,\epsilon)\in\mathcal A}
\epsilon(-1)^p T_{(n-(p+u)k)/5-v}^{(p)}(a),
\]
where a summand is included only if \(n-(p+u)k\) is divisible by five; negative truncation lengths contribute zero.

For \(0<a\le1/2\) and \(L\ge p\), the alternating-series bound is
\[
\left|T_L^{(p)}(a)-(1+a)^{-p-1}\right|
\le \binom{p+L+1}{p}a^{L+1}.
\]
The bound decreases with \(L\) in the ranges used here.

## 5. A finite certificate genuinely uniform in every k >= 101

Set \(K=101\) and \(M=19\). Write
\[
n=jk+s,\quad0\le s<k,\qquad c=k\bmod5\in\{1,2,3,4\}.
\]
For a numerator monomial \(\epsilon x^{uk+5v}\) and an index \(p\), put \(\alpha=j-p-u\). The term is present only if \(\alpha c+s\equiv0\pmod5\).

If \(\alpha<0\), its truncation length is negative and it vanishes. If \(\alpha>0\), replace it by \((1+a)^{-p-1}\) and use the lower truncation bound
\[
L\ge\left\lfloor\frac{\alpha K+s}{5}\right\rfloor-v.
\]
If \(\alpha=0\), keep the exact polynomial \(T_{s/5-v}^{(p)}\) until \(s\ge95\), then replace it by the same infinite sum with its explicit remainder.

Consequently offsets \(s=95,96,97,98,99\) represent every later offset in the same residue class. The remainder bounds improve as the actual offset increases. Since \(99<101\), every representative really occurs for every allowed \(k\).

The three searches end in windows \(j=7,13,9\), respectively. All approximants therefore have bounded degree, independent of \(k\). After clearing the denominator \((1+a)^{J+1}\), the verifier proves either
\[
-q_n>0\quad\hbox{(a negative witness)}
\]
or
\[
1-q_n>0\quad\hbox{(no one-to-zero deviation)}.
\]
Every discarded tail is retained in the error budget. Powers of \(a\) are factored out before bounding near zero, so the open endpoint \(a=0\) is treated uniformly.

Polynomial signs are enclosed by Horner evaluation over rational intervals, implemented entirely with scaled integer intervals. The parameter intervals are bisected until each branch has a negative witness and all preceding one-bit positions are certified nonescaping. All zero-bit positions are checked to be among the elementary unit-birth cases above.

The same parameter subdivisions work in all four residue classes of \(k\):

| Reference | Parameter range | Rational intervals per residue class | Largest necessary negative-witness index |
|---|---|---:|---:|
| Canonical \(R_0\) | \((0,1/2]\) | 7 | \(7k+5\) |
| Paired \(R_2\) | \((0,1/3]\) | 13 | \(13k+30\) |
| Mutated \(R_3\) | \((0,1/2]\) | 9 | \(9k+10\) |

For example, the paired interval \([23/96,1/4]\), which contains the difficult parameter region near \(0.2469\), is certified through the witness \(13k+30\). This certificate does not delete isolated algebraic parameters.

The JSON records every rational interval and its negative-witness position. The program regenerates every intervening inequality, rather than merely checking the final witnesses.

## 6. Exact treatment of 26 <= k <= 100

There are sixty allowed values of \(k\) in this range for each profile. Compute the reference coefficients as polynomials in \(\mathbb Z[a]\).

A first one-to-zero deviation requires a common zero of
\[
q_{n-5}(a),\quad q_{n-k}(a).
\]
If \(f\in\mathbb Z[t]\) is the monic minimal polynomial of \(a\), then \(f\) divides both coefficient polynomials. Its reduction modulo any prime remains monic of the same degree. Therefore
\[
\deg f\le\deg\gcd_{\mathbb F_2[t]}(\overline{q_{n-5}},\overline{q_{n-k}})
\]
whenever that gcd is nonzero. A degree at most two is impossible by Section 1.

This is a monic-factor argument. It must not be applied indiscriminately to arbitrary nonmonic common factors.

If the mod-two test does not decide the case, the verifier computes the exact gcd over \(\mathbb Z[t]\), factors it, discards nonmonic irreducible factors and factors of degree at most two, and uses exact real-root counting on each remaining monic factor. No remaining factor has a root in the relevant parameter interval.

An identically zero predecessor pair is not discarded: zero-to-one alternatives are checked against the unit-birth lemmas. An unhandled structural return at a one-bit causes the verifier to fail.

Finally, exact interval evaluation of selected coefficient polynomials proves the existence of a negative reference coefficient over the whole parameter interval. This is a separate check: excluding escapes alone would not establish the required contradiction.

The final consolidated run checked 180 profile/degree cases and performed 7032 exact polynomial gcd computations after the finite-field screen. All cases passed. It also independently compared the class formula against direct rational recurrence at 5223 test indices and checked 3750 tail enclosures. These latter finite tests supplement the proof and do not replace the uniform inequalities.

## 7. A global early-seed reduction

### Theorem 2: every hypothetical counterexample has a genuinely early first seed

Let \(k>25\), \(5\nmid k\), and suppose a finite factorization \(C=P_aQ\) with \(Q\ge0\) exists. Compare \(C\) with the canonical stream \(R_0\), and let \(d\) be the first differing digit. Then
\[
\boxed{
 d=2k-5h\quad\hbox{or}\quad d=3k-5h,
 \qquad h\ge1,\quad d>0,
}
\]
and the deviation creates \(q_d=1\).

**Proof.** The parameter is an algebraic integer and satisfies \(0<a<1/2\). On the canonical stream, the residue-zero chain is the positive geometric partial sum until well past \(3k\). On residue one,
\[
q_{k+5m}^{(0)}=\sum_{i=1}^m(-1)^{i+1}i a^i>0\qquad(m\ge1)
\]
through the window in question. Positivity follows by pairing decreasing alternating terms, since \(a<1/2\). A one-bit in residue two after \(2k\) has a strictly positive incoming predecessor from residue one. Thus no one-to-zero first deviation is possible before \(3k\).

A new unit in residue one before \(k\) forces a contradiction at \(k\), by the same geometric-shadow argument as Section 3.3. A new unit in residue four is impossible by Section 3.2. Hence a first deviation before or at \(3k\) must be a new unit in residue two at or before \(2k\), or in residue three at or before \(3k\).

The endpoint \(d=2k\) gives precisely the paired prefix and is excluded by Theorem 1. The endpoint \(d=3k\) gives the \(R_3\) prefix and is excluded by Theorem 1. If no deviation occurs through \(3k\), the canonical-prefix obstruction applies. The two remaining residue conditions are exactly the displayed forms with \(h\ge1\). ∎

When \(5\mid k\), the residue-zero chain already forces a negative coefficient at \(k\); these cases are elementary and separate.

Theorem 2 is a reduction, not the assertion that the later digits after an early seed are uniquely determined.

## 8. A uniform elementary witness for every early residue-two threshold profile

Let
\[
d=2k-5h>0,\quad h\ge1,
\]
and prescribe the Boolean stream
\[
R_{2,h}=\frac{1+x^k+x^d+x^{d+k}+x^{d+2k+5}}{1-x^5}.
\]
This stream agrees with the canonical stream before \(d\) and creates a unit there. It is a reference continuation, not a proved classification of all continuations after that unit.

### Theorem 3

For every \(k>25\), \(5\nmid k\), every permitted \(h\ge1\), and every \(0<a\le1/2\),
\[
\boxed{
[x^{9k+5-5h}]\frac{R_{2,h}}{P_a}<0.
}
\]

**Proof.** Put \(L=k+1-h\). The exact coefficient formula gives
\[
q_{9k+5-5h}=T_k^{(0)}-T_{k+1}^{(1)}+T_{k+1}^{(2)}
-T_L^{(3)}+T_L^{(4)}-1+a.
\]
The potentially remaining live terms cancel when \(h=1\), and vanish when \(h>1\). Replacing the five truncated sums by their infinite sums gives
\[
F(a)=\frac{a\left(a^5+4a^4+6a^3+3a^2-a-2\right)}{(1+a)^5}.
\]
The numerator in parentheses is convex on \([0,1/2]\), and its maximum there is \(-23/32\). Therefore
\[
F(a)\le-\frac{23}{243}a.
\]
The constraints imply \(k\ge26\), \(k+1\ge27\), and \(L\ge17\). The alternating-tail estimate yields
\[
\frac{|q_{9k+5-5h}-F(a)|}{a}
\le2^{-26}+(29+435)2^{-27}+(1330+7315)2^{-17}
=\frac{4426473}{67108864}<\frac{23}{243}.
\]
This proves the strict sign uniformly in both \(k\) and \(h\). ∎

The paired endpoint \(h=0\) is more delicate and is handled by Theorem 1. Its prescribed reference stream also has a two-witness elementary extinction proof: at \(13k+5\) for \(a\le6/25\), and at \(13k+30\) for \(6/25\le a\le1/2\). The supplementary packet check verifies the exact polynomial sign and remainder certificates for these two witnesses.

## 9. An additional low-parameter residue-three witness

For \(d=3k-5h>0\), \(h\ge0\), prescribe
\[
\widetilde R_{3,h}=\frac{1+x^k+x^{2k+5}+x^d+x^{d+k}}{1-x^5}.
\]
At \(N=5k+5\), the exact coefficient is
\[
T_{k+1}^{(0)}-T_{h+1}^{(1)}+T_{h+1}^{(2)}-1+a.
\]
The difference of the last two truncated negative-binomial sums is
\[
\sum_{i=1}^{h+1}(-a)^i\frac{i(i+1)}2\le-a+3a^2
\qquad(0<a\le1/4).
\]
Also \(T_{k+1}^{(0)}<1-a+a^2\). Hence the coefficient is strictly below
\(-a+4a^2\le0\). This handles these reference streams for \(0<a\le1/4\), not every possible later mutation.

At \(h=0\), the stream has the structural return \(q_{4k}=q_{3k+5}=0\). Choosing its digit at \(4k+5\) to be one creates a forbidden residue-four unit. Choosing zero produces exactly the reference \(R_3\) of Theorem 1. Thus this structural mutation has been retained and controlled, rather than removed by an arithmetic exceptional-parameter argument.

## 10. A branch-independent support constraint

For a finite nonnegative cofactor let \(T=\{t:q_t>0\}\). Whenever \(t\in T\), Boolean saturation at \(t+5\) gives
\[
q_{t+5}+q_{t+5-k}=1-aq_t\in(0,1).
\]
Therefore
\[
T+5\subseteq T\cup(T+k),
\]
and every occupied site has a successor with coefficient strictly between zero and one, with displacement \(5\) or \(5-k\). Choosing such successors in the finite fractional support produces a directed cycle. Modulo \(k\), every step is \(+5\); its length is a multiple of \(k\). Thus the fractional support meets every residue class modulo \(k\).

For example this implies \(\deg Q\ge2k-1\): fractional coefficients can occur only between indices \(5\) and \(\deg Q-k+5\). The main value of this observation is the support geometry, not this degree bound, which can be weaker than arithmetic degree bounds.

## 11. The exact remaining uniform problem

The still-unproved step is to control **all** continuations after the two early-seed forms in Theorem 2. Theorem 3 already supplies a uniform negative witness for one natural early residue-two continuation, but that cannot be promoted to a completion theorem without excluding or retaining its later deviations.

A concrete next finite-type construction uses the affine truncation lengths
\[
L_{p,r}(n,k,h)=\frac{n-pk-\tau_r(k,h)}5.
\]
For a chosen cutoff, mark each length as negative, one of finitely many exact nonnegative values, or a tail with an explicit remainder. Feasibility of a type is a system of affine integer inequalities and congruences in \((n,k,h)\). This retains the early-seed position instead of discarding it in a scalar terminal estimate. A proposed certificate must still track zero-bit unit births and one-bit simultaneous-zero returns; finite typability does not by itself establish their exclusion.

## References and provenance

The deductions and exact certificates in this note are developed in this conversation. The canonical residue-class formula and the relevant obstruction to naive deviation elimination are closely connected to the following sources. None of their unrerun computational claims is used as a black-box premise of Theorems 1–3.

1. Otakhon U. Kenjaev, *The trinomials 1+ax^3+x^k are not unfair factors of 0–1 polynomials*, manuscript dated 12 October 2026. In particular, the Outlook distinguishes canonical-branch extinction from the missing uniform spacing-five deviation argument. Source: `https://github.com/selloriybrendi/zero-one-trinomial-b3/blob/main/paper/b3_trinom.tex`. The manuscript lists Zenodo DOI 10.5281/zenodo.23311094; that deposit was not independently retrieved in this pass.
2. Alexander Dvorsky, *The Unfair 0–1 Polynomial Problem and High-Degree Trinomials*, arXiv:2608.19173v2, September 2026. Exact negative-binomial coefficient formulas and controlled tails are the transferable method used here; the paper's other claims are not needed for the certificates.
3. Idris–Sac-Épée, *Algorithmic aspects of Newman polynomials and their divisors*, arXiv:2601.11486, 2026. The distinction between bounded searches and closed-state nonexistence arguments motivates the finite-completion formulation.
4. Eric Rowland and Reem Yassawi, *Automatic congruences for diagonals of rational functions*, Journal de Théorie des Nombres de Bordeaux 27 (2015), 245–288; arXiv:1310.8635. This is a useful precedent for finite congruence encodings, not a theorem asserting that our whole parameter-dependent gcd problem is automatically finite-state.
5. Chen–Fan–Kolountzakis–Lai, *Weak tiling by unions of non-overlapping unit cubes*, arXiv:2609.34852v1, 28 September 2026. The saturation-to-support restriction suggests Section 10; the weak-tiling theorem itself has different hypotheses.
6. OpenAI mathematics repository, *Sharp binary-information contraction on the discrete cube*, 24 September 2026, No. 119 in the index. Its warning that a scalar profile loses compatibility motivates retaining both kinds of digit deviations; no entropy theorem is applied to the dice recurrence. Source: `https://github.com/openai/math/blob/main/preprints/Sharp-binary-information-contraction-on-the-discrete-cube-September-24-2026/build/main.tex`.
