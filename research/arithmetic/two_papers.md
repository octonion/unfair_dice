# Two unfair-dice papers: comparison and further deductions

**Research addendum — 7 December 2026.**

This note compares two papers.

- **[P8]** twinheterodox, *Any counterexample to Letac's dice conjecture has at least eight labels of submaximal probability*, Hexagon 2612.00708v1.
- **[PV]** twinheterodox, *If two unfair dice give equally likely sums, one die must assign at least three different probabilities to its numbers*, Hexagon 2612.00755v1.

It combines their arguments with the [coefficient-field note](coefficient_fields.md). The unrestricted unfair-dice conjecture remains unproved here. No claim of priority is made for the deductions.

## 1. Notation and the distinction between labels and values

Normalize the generating polynomials so that

$$
A,B\in\mathbb R_{\ge0}[x],\qquad A_0=B_0=1,\qquad
A,B\text{ monic},\qquad AB=C\in\{0,1\}[x].
$$

Every coefficient lies in $[0,1]$ and is an algebraic integer. A fractional coefficient lies in $(0,1)$; it is the normalized weight of a label whose probability is below the maximum on its own die. A coefficient equal to one is called a unit coefficient.

Write $h_A,h_B$ for the numbers of fractional **occurrences**, and $r_A,r_B$ for the numbers of distinct fractional **values**. Thus a die using $r_A$ fractional values uses $r_A+1$ distinct positive probabilities when it is unfair. A single value can occur at arbitrarily many labels.

At the first fractional index $t$, both factors are fractional and $A_t+B_t=1$. The common coefficient field is denoted by $K$; equality of the fields follows by formal division at zero.

We call the following condition R2:

$$
|\{(i,j)\in\operatorname{supp}A\times\operatorname{supp}B:i+j=n\}|\le2
\quad\text{for every }n.
$$

## 2. What the two supplied papers establish

### The earlier paper [P8]

Theorem 1 states that $h_A+h_B\le7$ forces fairness. Theorem 2 states that a counterexample with $h_A=1$ must have $h_B\ge8$. These statements allow arbitrary numbers of unit coefficients and arbitrary gaps between labels.

Corollary 3 states that prescribed supports with total cardinality at most eleven admit uniform sums exactly when every pair has a different sum, in which case the marginal laws are necessarily fair. This covers five versus six labels without R2.

The main proof has two distinct computational components:

1. The splits $2+4,3+3,2+5,3+4$ are excluded by rational linear relaxations, Boolean unit-position indicators, and a finite covering of exceptional positional coincidences by rational subspaces.
2. The splits $1+6,1+7$ are excluded by exact polynomial factorization, Sturm tests, number-field arithmetic, and additional subset-sum compatibility.

Section 5 reports 625 compact SMT certificates, together with two exact algebraic enumerations. The [repository audit](../../AUDIT.md) records the replay of both enumerations and all archived proofs.

### The newer paper [PV]

Theorem 1 proves fairness when $r_A\le1$ and $r_B\le1$, without any occurrence bound. Its proof turns a local classification into a strict violation of Cauchy–Schwarz.

Theorem 2 assumes $h_A=1$, with fractional value $a$, and proves

$$
r_B\ge\max\{3,2d-2\},\qquad d=[\mathbb Q(a):\mathbb Q].
$$

It further classifies the case $r_B=3$ as the golden-ratio possibility

$$
a=\frac{\sqrt5-1}{2},\qquad
\text{values of }A=\{1,a\},\qquad
\text{values of }B=\{1,a,a^2,a^3\}.
$$

The paper states that existence of a placement for this surviving family remains open.

Theorem 3 assumes R2. It proves that a counterexample has more distinct differences than sums, that each factor has at least two distinct fractional values, and that exactly two such values on one factor require at least four on the other.

### Comparison with the coefficient-field note

Our unrestricted theorem with $r_A=1,r_B\le2$ already contains [PV, Theorem 1] as a special case. Our theorem for coefficient-field degree four with $r_A=1,r_B=3$ concerns arbitrary occurrences and is not supplied by [PV, Theorem 2], whose first factor has exactly one fractional occurrence.

[P8]'s unrestricted five-by-six result is stronger than the five-by-six part of our old R2 small-support theorem. Our six-by-six R2 exclusion was outside [P8, Corollary 3].

The arguments combine to give stronger statements below.

## 3. Totally real coefficient fields are impossible for a counterexample

**Theorem.** If a totally real number field contains the coefficients of $A$ and $B$, then both factors are Boolean.

**Proof.** Put

$$
Q=AB^*=\sum_jq_jx^j,\qquad B^*(x)=x^{\deg B}B(x^{-1}),
\qquad N=C(1).
$$

The coefficients $q_j$ are nonnegative algebraic integers. Since

$$
QQ^*=CC^*,
$$

evaluation at one and comparison of central coefficients give

$$
\sum_jq_j=N,\qquad \sum_jq_j^2=N.
\tag{1}
$$

Let $M$ be the number of nonzero $q_j$, and $d=[K:\mathbb Q]$. For each such coefficient, every embedding is real and norm integrality gives

$$
\operatorname{Tr}_{K/\mathbb Q}(q_j^2)
=\sum_\sigma\sigma(q_j)^2
\ge d|\operatorname{Norm}_{K/\mathbb Q}(q_j)|^{2/d}
\ge d.
$$

Taking traces of the second identity in (1) yields $dN\ge dM$. Hence $M\le N$. Physical Cauchy–Schwarz gives

$$
N^2\le M\sum_jq_j^2=MN,
$$

so $M\ge N$. Equality forces every supported $q_j=1$. In particular

$$
[x^{\deg B}]Q=\sum_iA_iB_i=1.
$$

The index-zero term is already one, while the first fractional index would add $A_tB_t>0$. This is impossible. $\square$

No positivity at conjugate embeddings was assumed. Their coefficients only need to be real.

### Consequence: the stated golden-ratio family does not exist

All the weights in the displayed golden-ratio family lie in $\mathbb Q(\sqrt5)$, a totally real field. The theorem therefore excludes every placement of those weights, with arbitrary numbers of occurrences and arbitrary label gaps.

This deduction is independent of the lengthy classification in [PV, Section 4], and independent of the external trinomial theorem. It does not contradict that section's conditional classification; it excludes its surviving alternative.

## 4. One fractional occurrence requires at least four fractional values on the other factor

Assume $A=U+ax^t$ has exactly one fractional occurrence. We reproduce the coefficient-degree argument from [PV, Section 3] because it combines directly with Section 3 above.

If $U$ has only its two endpoints, the factor is a trinomial. As in [PV], we invoke Baravelli's trinomial theorem to exclude this case. The [repository audit](../../AUDIT.md) records the Lean build and comparator check for this external theorem.

Thus $U$ has an interior unit position. After reversing both factors if needed, its first positive position $r$ satisfies $0<r<t$. The row at $r$ forces $C_r=1$ and $B_r=0$. Formal division gives

$$
B=\sum_{i\ge0}(-a)^ix^{it}\frac{C}{U^{i+1}}.
\tag{2}
$$

For $1\le j<d$, the coefficient $B_{jt}$ has degree $j$ as a polynomial in $a$, with leading coefficient $(-1)^j$. At $jt+r$, the coefficient of $(-a)^j$ is

$$
[x^r]\frac{C}{U^{j+1}}=1-(j+1)=-j.
$$

The two coefficients therefore have different nonzero leading coefficients at each degree $j$. They cannot be rational, cannot coincide with each other, and cannot coincide with a value obtained at a different degree below $d$. Each is an actual fractional coefficient, because a zero or unit value would also give a polynomial relation of degree below $d$. Consequently

$$
r_B\ge2d-2.
\tag{3}
$$

A real quadratic field is totally real, and a rational fractional coefficient is impossible. Section 3 thus implies $d\ge3$. We obtain the strengthened result

$$
\boxed{h_A=1\quad\Longrightarrow\quad
d\ge3,\qquad r_B\ge2d-2\ge4}
\tag{4}
$$

for every hypothetical counterexample.

In probability language, the second die must use at least **five distinct positive probability values**, including its maximum. Combining with [P8, Theorem 2], it must have at least eight submaximal labels carrying at least four distinct submaximal values.

The case $r_B=3$ is already excluded by (3), which gives $d\le2$. The golden-ratio classification is not needed for this stronger conclusion.

The scope matters: (4) uses **one fractional occurrence** in $A$. It does not settle the case of one common fractional value repeated at several labels. In our remaining cubic-field, three-value problem, the first factor must therefore have at least two fractional occurrences. For the one-occurrence problem, the next possible counts $r_B=4$ or $5$ force $d=3$.

## 5. Under R2, each unfair factor needs at least three fractional values

This improves [PV, Theorem 3] by combining its Proposition 7 with the common-maximum lemma from our earlier work. The proof is independent of [P8]'s computational certificates.

### 5.1 Boolean squares and the common maximum

If nonzero Boolean polynomials $P,R$ and an integer polynomial $Q$ satisfy $PR=Q^2$, their normalized versions are equal after initial monomials and the sign of $Q$ are removed. At the first potentially differing coefficient, the identity is $p_n+r_n=2q_n$, forcing equality. This is Boolean square rigidity.

Under R2, a product of two coefficient-class indicators, one from each factor, is Boolean. Otherwise a row has exactly two equal weights $w$, forcing $w=1/2$, impossible for an algebraic integer. Every nonunit numerical product weight has a unique complementary weight $1-w$.

Let $\alpha,\beta$ be the minimum positive coefficients and $\gamma,\delta$ the largest fractional coefficients of $A,B$, respectively. Put $c_0=1-\alpha\beta$.

Suppose $\gamma<c_0$. The minimum product $\alpha\beta$ can only come from the two minimum classes $F,G$. Its complementary pair must use a unit of $A$, because a fractional coefficient of $A$ is smaller than $c_0$. If $U$ is the unit class of $A$ and $H$ is the $c_0$-class of $B$, the exact companion correspondence gives

$$
FG=UH.
$$

All coefficient-class products are Boolean, so

$$
(UG)(FH)=(FG)^2.
$$

Square rigidity forces $U/F$ to be a monomial. This contradicts the two unit endpoints and the strict interior placement of every fractional coefficient. Thus $\gamma\ge c_0$; interchanging factors gives $\delta\ge c_0$.

The nonunit product-weight set is complement-invariant. Its minimum is $\alpha\beta$, and its maximum is $\max(\gamma,\delta)$, because both factors have unit coefficients. Hence

$$
\boxed{\gamma=\delta=M=1-\alpha\beta.}
\tag{5}
$$

The first fractional coefficients are complementary, so $\alpha+\beta\le1$. Thus $\alpha\beta\le1/4$, with equality requiring $\alpha=\beta=1/2$, which is impossible for algebraic integers. In particular $M>3/4$.

### 5.2 The difference-triple input

We use [PV, Proposition 7], whose proof has been independently checked. If $A$ has exactly two distinct fractional values $a,c$, with $a$ occurring at its first fractional label, then

$$
a>\frac12,\qquad b=1-a,\qquad
E=a^2+b^2,\qquad c=\frac bE.
\tag{6}
$$

Moreover, $b$ is the minimum positive coefficient of $B$, and $B$ contains both

$$
H=1-ab,\qquad J=1-cb.
\tag{7}
$$

Here is the mechanism behind this input. Every difference triple gives three distinct weights $x_1,x_2,x_3$ on the first factor and $y_1,y_2,y_3$ on the second, satisfying

$$
x_i y_j+x_j y_i=1\quad(i\ne j).
$$

To see existence, fix the first fractional label $f$ of one factor. Every pair $(f,j)$ has weight below one, so it has a unique partner $(p,h)$ with the same sum. The largest opposite label cannot occur as $h$, since then $j<h$ and $p<f$ would make the partner a unit pair. Hence two distinct $j$'s use the same $h$, giving $f-h=p_1-j_1=p_2-j_2$. Interchange the factors to obtain a triple containing the other first fractional weight. In each triple, equality of two $x_i$'s forces equality of the corresponding $y_i$'s by the equations involving the third index. This would give a product of $1/2$, impossible by integrality. The same argument applies to the $y_i$'s.

 When $A$'s only positive weights are $1,a,c$, the three opposite weights must be

$$
s=\frac{a+c-1}{2ac},\qquad
v=\frac{1+c-a}{2c},\qquad
w=\frac{1+a-c}{2a}.
\tag{8}
$$

One of them equals $b=1-a$. The choice $b=v$ is impossible because it would give $2bc=b+c$.

For a fractional second-factor weight outside the three values in (8), the companion map on first-factor labels is a permutation: a repeated image would create a difference triple containing that outside weight. Taking an image of minimum first-factor weight $m=\min(a,c)$ therefore gives the lower bound $z\ge1-m$ for every outside weight $z$.

If $b=w$, then $c=b+2a^2<1$, forcing $a<1/2$. The other triple values satisfy $s=a/c$, $a<s<1/2<b<v$, and every outside weight is at least $b$. The complement of the pair $(c,1)$ weighs $1-c<a$. Since $s>a$ is the minimum opposite weight and $cs=a$, the first weight of the partner must be $a$. The second is $(1-c)/a=1-2a<b$, hence must be $s$. Thus $c(1-2a)=a$, which simplifies to

$$
a(1-a+a^2)=\frac14,
$$

impossible because the left side is an algebraic integer. Therefore $b=s$, and (8) gives exactly (6)–(7). Since $c<1$, (6) implies $a>1/2$; the other triple weights exceed $1/2$, and the outside-weight bound shows that $b$ is indeed the minimum.

### 5.3 The new contradiction

By (7),

$$
J-a=1-cb-a=b(1-c)>0.
$$

Thus the maximum fractional coefficient of $B$ is strictly larger than $a$. By the common-maximum identity (5), the maximum on $A$ is also larger than $a$. Since its only fractional values are $a,c$, we have $c>a$. Its minimum is therefore $a$, and (5) gives

$$
c=1-ab.
$$

Combine this with (6):

$$
\frac{b}{a^2+b^2}=1-ab,\qquad b=1-a.
$$

After clearing the denominator,

$$
a\bigl(2a^3-4a^2+5a-2\bigr)=0.
\tag{9}
$$

Since $a>0$, it is a root of $F(X)=2X^3-4X^2+5X-2$. This primitive cubic is irreducible modulo three: its reduction takes values $1,1,2$ at $0,1,2$, so it has no root in $\mathbb F_3$. It is therefore irreducible over $\mathbb Q$.

The monic minimal polynomial of $a$ would consequently be

$$
X^3-2X^2+\frac52X-1,
$$

which is not integral. This contradicts algebraic integrality of $a$.

The one-fractional-value case was already excluded under R2, either by the earlier Boolean rectangle argument or by [PV]'s difference triples. We have proved:

> **Theorem.** Under R2, any unfair factorization has at least three distinct fractional coefficient values in each factor.

Equivalently, under R2, if either die uses at most **three distinct positive probabilities**, both dice are fair. The other die's numbers of values and labels are unrestricted.

## 6. Consequences for occurrence counts and small supports

Let $U,V$ indicate unit classes, $F,G$ minimum classes, and $P,Q$ maximum classes. Equation (5) gives the disjoint Boolean identity

$$
FG=UQ+PV.
\tag{10}
$$

Write $u,v,f,g,p,q$ for their support cardinalities. Then

$$
fg=uq+pv,\qquad u\le f,\quad v\le g,\quad p\le f,\quad q\le g.
\tag{11}
$$

For example, Laurent reversal and coefficient inner products give

$$
uq=\langle FG,UQ\rangle
=\langle FQ^-,UG^-\rangle\le\min(fq,ug).
$$

The reversed class products remain Boolean because uniqueness of support sums is equivalent to uniqueness of the corresponding support differences. The second summand in (10) gives the remaining bounds.

Since every factor has at least two unit endpoints, its minimum fractional value occurs at least twice. Section 5 requires at least two other distinct fractional values. Therefore

$$
h_A,h_B\ge4.
\tag{12}
$$

If $h_A+h_B=8$, both equal four. Each factor then has exactly two units, two occurrences of its minimum, and one occurrence of each of its middle and maximum values. Thus it has exactly six supported labels.

For completeness, the earlier six-by-six contradiction works as follows. Write the two value lists as $1,a,x,M$ and $1,b,y,M$, with counts $(2,2,1,1)$. Product-weight multiplicities satisfy $n(w)=n(1-w)$. Modulo two, only $M^2,Mx,My,xy$ occur. If $x\ne y$, the three possible complementary pairings force $x=M$ or $y=M$; hence $x=y$ and $M^2+x^2=1$.

Put $z=Mx$. Then $x^2<z<1/2<1-z<M^2<M$. The weight $z$ receives two singleton mixed-product contributions, plus contributions in multiples of four. Its complement can only receive unit/fractional contributions, all in multiples of four. Thus $n(z)\equiv2\pmod4$ but $n(1-z)\equiv0\pmod4$, impossible.

Consequently

$$
\boxed{\text{R2 counterexample}\quad\Longrightarrow\quad h_A+h_B\ge9.}
\tag{13}
$$

This strengthens [P8]'s bound of eight under the additional R2 assumption. It does not raise the unrestricted bound.

Further consequences are:

- Under R2, a factor with at most five supported labels forces fairness, regardless of the size of the other support.
- Under R2, total support size at most twelve forces fairness.
- Two factors with exactly seven supported labels each also force fairness. Each would have exactly two unit labels: three units would require at least three minimum labels and two other fractional labels, exceeding seven. The $49-4=45$ nonunit pairs would then have to partition into two-element collision pairs, which is impossible.

### The exact nine-fractional-label profile

If $h_A+h_B=9$, the split is $4+5$. The four-label fractional side has unit/minimum/middle/maximum counts $(2,2,1,1)$. On the other side, (11) gives $2g=2q+v$. If $v=3$, the five fractional occurrences and at least three values force $g=3,q=1$, contradicting this equality. Larger $v$ are impossible because $g\ge v$ and at least two other fractional values occur. Hence $v=2$, and $g=q+1$ forces $g=2,q=1$.

The two remaining fractional labels on the seven-label factor could initially share a middle value or have distinct middle values. Appendix A excludes the repeated-middle case. Consequently, after interchanging factors if necessary, every R2 counterexample with exactly nine fractional labels must have

$$
\begin{array}{c|c|c}
&\text{coefficient values}&\text{occurrence counts}\\ \hline
A&(1,a,x,M)&(2,2,1,1)\\
B&(1,b,y,z,M)&(2,2,1,1,1),
\end{array}
$$

where $0<a<x<M<1$, $0<b<y<z<M$, $M=1-ab$, and $a+b\le1$. Thus the support sizes are six and seven, and the numbers of distinct fractional values are three and four.

This last configuration remains unresolved. These statements therefore do not establish fairness for every pair with at most seven labels on each factor.

## 7. Other useful ingredients and limits

### The Cauchy–Schwarz proof of [PV, Theorem 1]

After interchanging factors if necessary, write $A=U+aF,B=V+bG,a+b=1$ with $ab+\ell b=1$ at twice the first fractional index. Local row equations give an integer $\ell\ge2$ and

$$
UG=FV+\ell FG,
$$

where $FV,FG,UV$ are Boolean and pairwise disjoint. Put $N=UG$, $M=FG$, $T=UV+\ell N$. Then $N^2=MT$. Cauchy–Schwarz on the unit circle requires

$$
\|N\|_2^4\le\|M\|_2^2\|T\|_2^2.
$$

The local coefficient counts instead give the positive discrepancy

$$
\|N\|_2^4-\|M\|_2^2\|T\|_2^2
=\ell(\ell-1)f^2vg>0.
$$

This proof is correct and useful as a model for replacing unbounded positional information by finitely many exact norm identities. It is related to the Gram/Bessel method in our quartic argument, though it addresses a smaller value class.

### The difference count in [PV, Theorem 3]

In a difference fiber of size $h$, the matrix with entries $1-x_i y_j-x_j y_i$ is diagonal with nonzero diagonal, because all off-diagonal cross sums equal one and no product weight equals $1/2$. It is a sum of three rank-one matrices, so $h\le3$.

A companion-pair pigeonhole argument forces at least one difference triple. Counting unordered collisions gives

$$
|\operatorname{supp}A-\operatorname{supp}B|
-|\operatorname{supp}A+\operatorname{supp}B|
=\#\{\delta:r_-(\delta)=3\}>0.
$$

Thus R2 together with at least as many sums as differences forces fairness. This is a useful independent support criterion; it does not bound all difference fibers by two.

### The fixed-size encoding gap remains

Neither supplied paper proves the uniform arithmetic bound needed to turn tensor amplification into a contradiction. Our exact tensor encoding stabilizes to the field embeddings, while coefficient heights grow in their coordinate expressions. [P8]'s finite certificate systems have size controlled by the number of fractional labels; that number generally grows under tensorization. [PV]'s global polynomial identities are more compatible with unbounded occurrence counts, but no general spectral or height bound follows from them here.

The common-value problem with several fractional occurrences in the first factor and three fractional values in the second factor over a cubic coefficient field remains unresolved. The four nonzero values of the second factor, including $1$, are then linearly dependent over $\mathbb Q$; the three fractional values alone need not be. The unrestricted unfair-dice conjecture remains unresolved.

## 8. Verification record and sources

The two source papers were read in full, and key displayed formulas were visually checked. Theorem 1 and the analytic/algebraic arguments used from [PV], especially the degree bound and Proposition 7, received independent mathematical checks. The new deductions in Sections 3–6 were also independently checked.

The companion script verifies the Cauchy–Schwarz discrepancy, the difference-triple formulas, the eliminations in Proposition 7, the irreducible nonmonic cubic obstruction, the small-count reductions, and the multiplicities and algebraic identities in Appendix A using exact arithmetic. These checks audit algebra; the general statements rely on the written proofs.

See the [repository audit](../../AUDIT.md) for the external replays. The direct exclusion of the golden-ratio family and the new R2 theorem do not depend on either of those external computations.

### References

1. twinheterodox, *Any counterexample to Letac's dice conjecture has at least eight labels of submaximal probability*, Hexagon 2612.00708v1. https://hexagonmath.org/2612.00708v1
2. twinheterodox, *If two unfair dice give equally likely sums, one die must assign at least three different probabilities to its numbers*, Hexagon 2612.00755v1. https://hexagonmath.org/2612.00755v1
3. A. Baravelli, *The Unfair 0–1 Polynomial Conjecture for Trinomial Factors*, Hexagon 2611.00674v2. https://hexagonmath.org/2611.00674v2
4. [Coefficient-field note](coefficient_fields.md), *A proof attempt on the unfair-dice conjecture*, 7 December 2026, especially the totally real criterion, Boolean square rigidity, coefficient-class count bounds, quartic theorem, and tensor stabilization theorem.

## Appendix A. Excluding the repeated-middle six-by-seven configuration

Suppose the class values and counts are

$$
A:(1,a,x,M)\text{ with counts }(2,2,1,1),\qquad
B:(1,b,y,M)\text{ with counts }(2,2,2,1),
$$

where $0<a<x<M$, $0<b<y<M$, $M=1-ab$, and $a+b\le1$.

For each nonunit numerical product weight $w$, let $n(w)$ count its occurrences among all supported pairs. Complement pairing gives $n(w)=n(1-w)$. Modulo two, only $M^2$ and $Mx$ have odd class-product multiplicities. These two weights are distinct, so

$$
M^2+Mx=1,\qquad x+M=1/M.
\tag{A1}
$$

Subtract one occurrence of each of these complementary weights and divide all remaining multiplicities by two. The resulting integer multiset is still invariant under complementation. Its parity is represented by the six labelled entries

$$
aM,\quad x,\quad xb,\quad xy,\quad Mb,\quad My.
\tag{A2}
$$

This assertion allows numerical coincidences: coincident entries cancel modulo two. To check the bookkeeping explicitly, the original product has six labelled weights $a,b,y,M,ab,ay$ of multiplicity four, the six in (A2) of multiplicity two, and $Mx,M^2$ of multiplicity one, besides the four unit/unit pairs. The nonunit multiplicities sum to $24+12+2=38$.

The entry $xb$ cannot coincide with another entry except $aM$: it is strictly below $x,xy,Mb,My$. It cannot have a complementary entry in (A2). Indeed $aM,xy,xb<Mx=1-M^2<1/2$, while

$$
xb+Mb=b(x+M)=b/M<1,\qquad xb+My<Mx+M^2=1.
$$

For the remaining entry $x$, put $p=ab<1/4$. Equation (A1) gives

$$
x=\frac{p(2-p)}{1-p}\le\frac73p.
$$

Since $a+b\le1$,

$$
x(1+b)\le\frac73b(1-b^2)
\le\frac{14}{9\sqrt3}<1.
\tag{A3}
$$

The middle bound is the maximum of $b-b^3$ on $[0,1]$. Thus $xb+x<1$ too. Parity invariance therefore forces

$$
aM=xb.
\tag{A4}
$$

Combining (A1), (A4), and $ab=1-M$ yields

$$
b^2=\frac{M^2}{1+M},\qquad
a+b=\frac1{M\sqrt{1+M}}\le1.
$$

Hence $M^3+M^2\ge1$. Direct factorization gives

$$
b^2-x^2=
\frac{(1+M-M^2)(M^3+M^2-1)}{M^2(1+M)}\ge0,
$$

so $b\ge x$.

Cancel the equal entries $aM,xb$ from (A2). In the remaining parity list $\{x,xy,Mb,My\}$, the value $xy$ is distinct from all others: $xy<x$, $xy<My$, and $xy<Mb$, the last because $y<M$ and $x\le b$. It also has no complement among the remaining entries:

$$
xy+x<x(1+M)\le1,
$$

where the final inequality is equivalent to $M^3+M^2\ge1$;

$$
xy+My=y(x+M)=y/M<1;
$$

$$
xy+Mb<M(x+b)<M(x+M)=1.
$$

It cannot be self-complementary either, since a product weight cannot equal $1/2$. Thus an uncancelled odd entry has no complementary odd entry, contradicting parity invariance. This excludes the repeated-middle configuration. $\square$
