# A computer-assisted proof for an asymmetric four-term unfair-dice family

**Date:** 7 December 2026. **Status:** Research proof with exact rational and integer certificates; not a Lean formalization. The analytic estimates, finite case lists, and certificate construction have received independent checks within this research session. Novelty has not been established, and the result does not resolve the general unfair dice conjecture.

## Theorem

Let $m\ge1$, $0<r<2m$, and $r\ne m$ be integers. Let
$$
 A(X)=1+aX^r+X^m+X^{2m},\qquad a\ge0.
$$
Suppose $B\in\mathbb R[X]$ is monic with nonnegative coefficients, and $AB$ has every coefficient in $\{0,1\}$. Then $A$ and $B$ both have every coefficient in $\{0,1\}$.

### Midpoint-support corollary

Under the same factorization hypotheses, **every factor with at most four support elements whose support contains the midpoint of its two endpoints is Boolean**, and so is its cofactor. Equivalently, after removing a monomial factor, every support
$$
 \{0,r,m,2m\},\qquad 0<r<2m,\quad r\ne m,
$$
is fair; no coefficient at the midpoint needs to be assumed in advance.

Indeed, normalization gives constant and leading coefficients 1. Suppose first $r<m$. If the coefficient at $m$ were fractional, it would be the last fractional coefficient. The elementary last-fraction reflection lemma would then require the coefficient at $2m-m=m$ to vanish, contrary to its being supported. For completeness, in the reversed factor the midpoint would be the first fractional index, so coefficient recursion gives a positive cofactor coefficient equal to one minus that midpoint coefficient. The product coefficient at degree $2m$ would then receive both its unit contribution and the positive product of the two midpoint coefficients, a contradiction. Thus the midpoint coefficient is 1, and the theorem applies. For $r>m$, reverse the factorization first. The case with no fourth support element is a symmetric three-term support and follows from the same reflection lemma. This corollary does not assert fairness for arbitrary four-term supports.

The proof extends the strip-and-Fourier method developed for trinomial factors in Alessandro Baravelli's [*The unfair 0–1 polynomial conjecture for trinomial factors*](https://hexagonmath.org/2611.00674v2). Its new components are a Fourier filter for $1+y+y^2+\lambda z$, nine forced product rows, exact finite inequalities that restrict adjacent strip widths, and a counting contradiction around the resulting periodic sequence.

We first prove the theorem when $0<r<m$. Reciprocal reversal gives the remaining range: the reciprocal of $A$ is $1+aX^{2m-r}+X^m+X^{2m}$, with $0<2m-r<m$. Remove any monomial factor from $B$ before reversal; its constant coefficient then equals 1, so its reciprocal is again monic.

The proof has four parts. Algebraic integrality supplies an expanding conjugate $\lambda$. A lattice lift turns positivity into a periodic sequence of strips with widths summing to $m$ and drop depths summing to $r$. A Fourier estimate and exact polynomial certificates force each width to be at most 4 and forbid specified width 4 transitions. A final pairing of adjacent strips contradicts $m>r$.

## Normalization and conjugates

Remove a monomial factor from $B$. Its constant coefficient is then 1 because the constant coefficient of $AB$ is nonzero and binary. Since both factors are monic and nonnegative, the coefficients of each occur as nonnegative summands in suitable coefficients of the product. All their coefficients therefore lie in [0,1], so only $0<a<1$ needs exclusion. The coefficient $a$ is an algebraic integer: it is an elementary symmetric function in roots of the monic integer polynomial $AB$. Its norm is a nonzero integer, so an embedding $\sigma:\mathbb Q(a)\to\mathbb C$ has $\lambda=\sigma(a)$, $R=|\lambda|>1$.

Write $B=\sum b_nX^n$, $C=AB=\sum c_nX^n$, with zero extension outside finite support. The recurrence
$$
 b_n+b_{n-m}+b_{n-2m}+a b_{n-r}=c_n
$$
also proves $b_n\in\mathbb Z[a]$. If $b_n>0$, then $c_{n+r}=1$, hence
$$
 1-\lambda\sigma(b_n)=\sigma(b_{n+r})+\sigma(b_{n+r-m})+\sigma(b_{n+r-2m}).
$$
For $b_n=0$, use $1=1+0+0$. Thus for the finite set $D=\{\sigma(b_n):n\in\mathbb Z\}$,
$1-\lambda D\subseteq D+D+D$. Taking diameters, and observing $0,1\in D$, gives
$$
 1<R\le3.
$$

## Strip geometry

Put $b_{i,j}=b_{im+jr}$ and $c_{i,j}=c_{im+jr}$. Then
$$
 b_{i,j}+b_{i-1,j}+b_{i-2,j}+a b_{i,j-1}=c_{i,j}.
$$
A positive left entry contributes strictly between 0 and 1. The Boolean product entry must then be 1, so there is a positive entry at the same row or below in the next column. Starting from $b_{0,0}=1$ gives all nonnegative columns. The identity $b_{i,j+m}=b_{i+r,j}$ then gives all negative columns too, without requiring coprimality. Each column has finite support, its bottom $s(j)$ is nonincreasing, and
$$
 s(j+m)=s(j)-r.
$$
At a drop of depth $d$, the newly exposed entries have zero left inputs. Their three-term adjacent sums are binary, so the entries themselves are binary, start with 1, and no two 1s have distance less than 3. The last two entries below the old bottom must be 0: otherwise the old bottom's product entry would exceed 1 because its left input is positive. In particular $d\ge3$. Every new word consequently begins 100 and ends 00.

A strip runs from one drop column to the next, including both. In one period, the sum of drop depths is $r$ and the sum of widths is $m$. Hence some widest strip has integer width $k$ with
$$
 k\ge3m/r>3.
$$
If $r<3$, the impossibility of even one drop already gives a contradiction; no special treatment is required in the argument.

In coordinates where a strip starts at row 0, column 0, the entries in rows -1 and -2 vanish until and including its final column. At column 0, the first three cofactor entries are 100. At each subsequent step its bottom entry satisfies
$p_j=1-a p_{j-1}>0$. It forces the product entries in rows 0,1,2 to equal 1.

Let $G(y)=1+y+y^2$, and let $V_j$ encode the first three embedded cofactor rows, modulo $y^3$. Then
$$
 G V_j+\lambda V_{j-1}=G \pmod{y^3},\qquad V_0=1.
$$
For the actual column differences $\Delta_j=V_j-V_{j-1}$, including the first step,
$$
 \Delta_j=(-\lambda)^jG(y)^{-j}\pmod{y^3}.
$$
In particular the first three differences at the final step are
$$
 (-\lambda)^k\left(1,\ -k,\ \frac{k(k-1)}2\right).
$$

## The new Fourier estimate

For $1\le|\lambda|=R\le3$, set $x=R^2$,
$$
 F(y,z)=G(y)+\lambda z,\quad Q(y)=G(y)^2-xy^2,\quad
 P(y)=(1-y)^2Q(y)^2.
$$
On the unit torus, $Q/y^2=|G|^2-x$. Thus $P/F$ extends continuously by zero at the zeros of $F$. Its Fourier coefficients obey
$$
 \sum_{n,s\in\mathbb Z}|\widehat K(n,s)|<35R^3,\qquad K=P/F.
 \tag{F}
$$

Here is a complete derivation. Rotation of $z$ permits $\lambda=R$. Write $y=e^{i\theta}$, $b=1+2\cos\theta$, $h=b^2$, $u=3-b$, and $w=4-(b-1)^2=(b')^2$. Then $G=yb$, $Q=y^2(h-x)$, and $(1-y)^2=-yu$. For $j\ge0$, define the geometric profiles
$$
 g_j(b)=\frac{(h-x)^2(-R)^j}{b^{j+1}}\quad(|b|>R),\qquad
 g_{-j-1}(b)=\frac{(h-x)^2(-b)^j}{R^{j+1}}\quad(|b|<R),
$$
with zero extension off each specified branch. At the finitely many switching angles use zero.

Then
$$
 K(y,z)=-\sum_{s\in\mathbb Z} y^{4-s}\psi_s(\theta)z^s,\qquad
 \psi_s=u g_s.
$$
Consequently its Fourier absolute sum is $\sum_{s,p}|\widehat\psi_s(p)|$. Each profile is continuously differentiable; the double zero at the switches ensures this.

Set $\ell_s=|s+1/2|$ and $M=(h+x)(h-x)^2/2$. The geometric-series identities, away from the switch, are
$$
 \sum_s\ell_sg_s^2=M,\quad
 \sum_s\ell_s(\ell_s^2-\tfrac14)g_s^2=3hx(h+x),\quad
 \sum_s\ell_s(g'_s)^2=\tfrac32(3h^2+x^2).
$$
They follow directly from $\sum_{j\ge0}(j+\tfrac12)t^j=(1+t)/(2(1-t)^2)$ and its derivatives. These are the same universal branch identities used by Baravelli; only the angular parametrization and multiplier are changed here.

Weighted Cauchy–Schwarz and Parseval give
$$
 \sum_{s,p}|\widehat\psi_s(p)|\le\sqrt{SE},
$$
where
$$
 S=2\sum_{j\ge0}\sum_{p\in\mathbb Z}
       \frac1{\ell(\ell^2+4+p^2)},\quad \ell=j+\tfrac12,
$$
and
$$
 E=\sum_s\ell_s\left\langle
        (\ell_s^2+4)\psi_s^2+(\psi'_s)^2\right\rangle.
$$

Apply Jensen to the convex function $t\mapsto1/(\ell^2+47/12+t)$ on each unit interval centered at an integer, whose mean squared coordinate is $p^2+1/12$, and integrate over the real line. This gives
$$
 S\le2\pi\sum_{j\ge0}
 \frac1{\ell\sqrt{\ell^2+47/12}}
 \le2\pi\left(1+\frac5{18}+\frac{12}{95}+\frac13\right).
$$
For the first three terms use respectively square-root lower bounds $2,12/5,19/6$; for $j\ge3$, use
$1/(j+1/2)^2\le1/j-1/(j+1)$.

Since $u''=b-1$, integration by parts gives
$$
 E=\left\langle u^2\left(\frac{17}4M+3hx(h+x)
                 +\frac32w(3h^2+x^2)\right)-u(b-1)M\right\rangle
   =\frac{55x^3+74x^2+33x+285}{4}
   \le\frac{447}{4}x^3.
$$
The displayed equality is a polynomial expansion: use the constant term of
$b=1+z+z^{-1}$, whose moments of orders 0 through 8 are
$1,1,3,7,19,51,141,393,1107$.
The signed integration-by-parts term is absolutely summable by the first branch moment, so the summation is justified. The nonnegative moment sums use monotone convergence.

Using $\pi<22/7$, the product of these bounds is
$$
 SE\le\frac{4869469}{3990}R^6<1225R^6.
$$
This proves (F).

The lattice pullback arrays need not have finite support on $\mathbb Z^2$, but they are bounded. Absolute summability therefore justifies convolution reassociation. If $D_b$ and $D_c$ are the global arrays of adjacent-column differences, their convolution equation is $F*D_b=D_c$. Every entry of $D_c$ is in $\{-1,0,1\}$. Since the Fourier coefficients of $K$ are absolutely summable and $KF=P$, convolution reassociation gives $P*D_b=\widehat K*D_c$. Applying (F) therefore gives
$$
 |(P*\Delta)_{i,j}|<35R^3
$$
at every cell.

## Boundary terms and contradiction

The coefficients of $P$, from degree 0 through 10, are
$$
 1,\ 2,\ 3-2x,\ 0,\ x^2-3,\ -2x^2+4x-6,\
 x^2-3,\ 0,\ 3-2x,\ 2,\ 1.
$$
At row 2 of the last column, the contribution from nonnegative rows is
$$
 (-\lambda)^k H,\qquad
 H=\frac{(k-2)(k-3)}2-2x.
$$
The negative-row contributions are a binary new word, with its last two entries zero and 1s separated by at least 3. Thus the boundary term comes from a separated subset of the last six coefficients
$$
 q,\ v,\ 0,\ t,\ 2,\ 1,\qquad
 q=-2x^2+4x-6,\ v=x^2-3,\ t=3-2x.
$$
There are at most two selected nonzero entries. If $q$ is selected, the only nontrivial added terms are $t,2,1$. If $q$ is not selected, the possibilities are single entries or $v+2,v+1$. For $x=R^2$, $1\le R\le3$, all these have modulus at most $8R^3$:
$$
 |q|\le2R^4+2\le8R^3,\quad
 |q+t|=2R^4-2R^2+3\le7R^3;
$$
adding 1 or 2 to $q\le-4$ decreases its modulus; the other cases are bounded by $6R^3$ or less. Therefore
$$
 R^k H<43R^3
 \tag{*}
$$
whenever $H\ge0$.

If $k\ge12$, put $A_0=(k-2)(k-3)/2\ge45$. Since $1\le x\le9$,
$H=A_0-2x>0$, and
$$
 R^{k-3}H\ge x(A_0-2x)\ge A_0-2\ge43.
$$
The middle inequality follows from
$$
 x(A_0-2x)-(A_0-2)=(x-1)(A_0-2x-2)\ge0.
$$
This contradicts (*). Hence every strip has width at most 11.

## Six forced rows and exact inherited values

By the strip geometry above, a widest strip has width at least 4. The entry in row 2 at step 3 is $a^2(1-3a)$, so $a\le1/3$; equality is excluded because $a$ is an algebraic integer. Thus $0<a<1/3$.

On every strip, the bottom entry satisfies $1-a\le p_j\le1$. The next entry satisfies
$$
 q_j=a(p_{j-1}-q_{j-1}),\qquad 0<q_j\le a\quad(j\ge1).
$$
Hence row 3 of the product is 1. Since the sum of the first three cofactor entries is at most 1, row 3 of the cofactor is at least $p_j-a\ge1-2a>0$. This forces product digits 1 also in rows 4,5. These arguments apply through the endpoint because the two rows immediately below the old bottom vanish at the ending drop.

Let the widest strip have width $k$, its predecessor width $1\le v\le k$, and the intervening drop have depth $d\ge3$. In the first six rows,
$$
 \Delta_k=(-\lambda)^kG^{-k}(1+\alpha y^3+\beta y^4+\gamma y^5)\pmod{y^6}.
$$
Put $z=(-\lambda)^v$. The possibilities for the inherited coefficients are exactly:
$$
\begin{array}{c|ccc}
d&\alpha&\beta&\gamma\\ \hline
3&z&-vz&v(v-1)z/2\\
4&-1/\lambda&z&-vz\\
5&-1/\lambda&-1/\lambda&z.
\end{array}
$$
For $d\ge6$, the four possible triples are
$$
(-1/\lambda,-1/\lambda,-1/\lambda),\quad
(1,0,0),\quad(-1/\lambda,1,0),\quad(-1/\lambda,-1/\lambda,1).
$$

To justify the table, use the same auxiliary initial difference as Baravelli:
$\Delta_0=(V_0-V_{-1})+(C_0-U)/\lambda$, with $U$ the six ones.
At old rows 0,1,2, the ending product digits are 1, so old differences are inherited without correction. At newly exposed rows, the cofactor word is binary with 1s separated by at least 3. It starts 100 and ends 00. Thus a drop of depth 4 has new word 1000 and depth 5 has 10000. A newly exposed zero with product digit 0 contributes $-1/\lambda$, one with product digit 1 contributes 0, and a new 1 contributes 1. This gives every entry above.

## Filter coefficients and necessary inequalities

Write $x=R^2$, $u=R^{k-3}$, $h=k-2$, and
$$
 H_i=[y^i]P(y)G(y)^{-k}.
$$
In particular
$$
 H_1=-h,\quad H_2=(k-2)(k-3)/2-2x,
$$
$$
 H_4=\frac{k^4-14k^3-24k^2x+47k^2+24kx-10k+24x^2-72}{24},
$$
$$
 H_5=-\frac{k^5-20k^4-40k^3x+95k^3+120k^2x-40k^2
        +120kx^2+160kx-516k+240x^2-480x+720}{120}.
$$

The negative-row binary word gives boundary errors at rows 1,2 of modulus at most $8R^3$. The row 2 enumeration was proved above. For row 1 the potentially selected coefficients, after the two zero rows are removed, are $v,q,v,0,t,2,1$, with $v=x^2-3$, $q=-2x^2+4x-6$, and $t=3-2x$; selections have gaps at least 3. The only additional sum beyond the row 2 cases is $v+t=R^4-2R^2$, whose modulus is at most $3R^3$ on $1\le R\le3$. At rows 4,5 the boundary modulus is at most $2R^3$: the only possible nonzero contributions come from a separated subset of $3-2x,2,1$, and at most one of these is present. Moreover
$\max(|3-2x|,2)\le2R^3$ for $1\le R\le3$.

Combining with the proved Wiener bound $35R^3$ therefore gives
$$
 hu<43,\quad |H_2|u<43,
$$
$$
 |H_4-h\alpha+\beta|u<37,\quad
 |H_5+H_2\alpha-h\beta+\gamma|u<37.
 \tag{N}
$$
For $7\le k\le11$, the first inequality implies $R<2$, since at $R=2$ its left side is at least $5\cdot2^4=80$. Thus it suffices to work on $1\le R\le2$.

On this interval, put $B=-H_4>0$ and $C=H_5>0$. Also $H_2>0$. The values of $B(1),C(1),h$, and $H_2(1)$ are
$$
\begin{array}{c|rrrr}
k&B(1)&C(1)&h&H_2(1)\\\hline
7&51&80&5&8\\
8&64&144&6&13\\
9&71&227&7&19\\
10&67&324&8&26\\
11&46&425&9&34.
\end{array}
$$
Here $B$ is increasing in $x\in[1,4]$, and the concave quadratic $C$ has $C(4)\ge C(1)$, so $B\ge B(1)$, $C\ge C(1)$.

### Drops of depth at least 5

For depth 5 and the first or fourth depth-at-least 6 triple,
$$
 |H_4-h\alpha+\beta|
   \ge B-(h-1)/R\ge B(1)-h+1>37.
$$
For the triple $(1,0,0)$, this modulus is $B+h>37$.
For the triple $(-1/\lambda,1,0)$, row 5 has modulus at least
$C-H_2/R-h\ge C(1)-H_2(1)-h>37$.
Every case contradicts (N), because $u\ge1$.

### Depth 3: exact univariate certificates

Put $D=h+v$, $E=H_2+hv+v(v-1)/2$. Reverse triangle gives
$$
 |H_4-h\alpha+\beta|\ge|B-DR^v|,\quad
 |H_5+H_2\alpha-h\beta+\gamma|\ge|C-ER^v|.
$$
Therefore (N) requires all of the following polynomials in $R$ to be strictly negative:
$$
 hu-43,\quad H_2u-43,\quad -H_2u-43,
$$
$$
 \pm(B-DR^v)u-37,\qquad \pm(C-ER^v)u-37.
 \tag{D3}
$$

### Depth 4: exact univariate certificates

Triangle inequalities give
$$
 |H_4-h\alpha+\beta|\ge|B-R^v|-h/R,
$$
$$
 |H_5+H_2\alpha-h\beta+\gamma|\ge|C-DR^v|-H_2/R.
$$
Consequently (N) requires the first three polynomials above and all four polynomials
$$
 [\pm R(B-R^v)-h]u-37R,\qquad
 [\pm R(C-DR^v)-H_2]u-37R
 \tag{D4}
$$
to be strictly negative.

The accompanying exact certificate shows this simultaneous negativity is impossible for every
$k\in\{7,8,9,10,11\}$, $1\le v\le k$, and $R\in[1,2]$.
There are 90 $(k,v,d)$ cases for $d=3,4$, covered by 154 dyadic intervals. Every endpoint denominator is at most 16.

The certificate format names, for each interval, one polynomial from (D3) or (D4) whose Bernstein coefficients on that interval are all nonnegative. For a polynomial $p(a+(b-a)t)=\sum_j c_jt^j$ of degree $n$, these coefficients are exactly
$$
 \beta_\ell=\sum_{j=0}^{\ell}c_j\frac{\binom{\ell}{j}}{\binom{n}{j}}.
$$
Then $p(a+(b-a)t)=\sum_{\ell=0}^n
 \beta_\ell\binom n\ell t^\ell(1-t)^{n-\ell}\ge0$ on $0\le t\le1$.
Each such nonnegative polynomial contradicts its required strict negativity.

Files:
- `certify_g3_widths.py`: exact rational generation and verification;
- `g3_small_width_certificates.json`: the 154 interval witnesses.

The script reported 90 cases,154 accepted intervals, and zero failed intervals. Its generation uses dyadic bisection from [1,2]; it never uses floating point approximations. Together with the preceding analytic exclusion of widths at least 12, this proves that every strip has width at most 6.

## Nine forced product rows

Fix any strip, with the first occupied row in its initial column numbered 0. Write $b_{i,j}$ for the real cofactor entries. Columns $j=1,\ldots,k$ include the endpoint column at the next drop. Rows $-1,-2$ are zero throughout this range, so the ordinary row recurrence remains valid at the endpoint.

The initial cofactor entries in rows 0,1,2 are $(1,0,0)$. The first-six-row argument above gives, for every $j\ge1$ through this endpoint,
$$
 c_{i,j}=1\quad(0\le i\le5),
$$
$$
 1-a\le p_j:=b_{0,j}\le1,
 \qquad a(1-2a)\le q_j:=b_{1,j}\le a,
 \qquad b_{3,j}\ge1-2a>0.
 \tag{1}
$$
The lower bound on $q_j$ follows from
$q_j=a(p_{j-1}-q_{j-1})$, with $(p_0,q_0)=(1,0)$.

Subtracting the row 3 product equation from the row 4 equation gives
$$
 b_{4,j}=b_{1,j}+a(b_{3,j-1}-b_{4,j-1}).
 \tag{2}
$$
For $j\ge2$, the preceding column already has $b_{3,j-1}\ge1-2a$. Its row 4 equation implies $b_{4,j-1}\le1-b_{3,j-1}\le2a$. Hence
$$
 b_{4,j}\ge a(1-2a)+a(1-4a)
       =2a(1-3a)>0.
 \tag{3}
$$
For the first step, (2) instead reads
$$
 b_{4,1}=a(1+b_{3,0}-b_{4,0})\ge0.
$$
If equality holds, then $b_{3,0}=0$ and $b_{4,0}=1$. The initial column's row 5 product coefficient is at most 1, so $b_{5,0}=0$. The first-step bottom triple is $(1-a,a,0)$, giving $b_{3,1}=1-a$. Its row 5 equation then gives $b_{5,1}=a>0$. Therefore in every case
$$
 b_{4,j}+b_{5,j}>0\qquad(1\le j\le k).
 \tag{4}
$$
Since the coefficient 1 terms of $A$ shift by 0,1,2 rows, (4) forces $c_{6,j}=1$. Also the row 5 equation implies
$b_{3,j}+b_{4,j}+b_{5,j}\le1$. Consequently
$$
 b_{6,j}=1-b_{4,j}-b_{5,j}-a b_{6,j-1}
 \ge b_{3,j}-a\ge1-3a>0.
$$
This forces $c_{7,j}=c_{8,j}=1$. We have proved
$$
 \boxed{c_{i,j}=1\quad(0\le i\le8,\ 1\le j\le k)}.
 \tag{5}
$$
No assumption was made about the initial values of rows 3 through 8 beyond the global coefficient constraints. Thus (5) applies independently to every strip and to every endpoint.

## Nine-row difference recurrence and complete finite case list

Put $G(y)=1+y+y^2$, and let $V_j$ denote the first nine embedded cofactor rows in $\mathbb C[y]/(y^9)$. Set $U=1+y+\cdots+y^8$. Equation (5) gives
$$
 GV_j+\lambda V_{j-1}=U\pmod{y^9},\qquad 1\le j\le k.
$$
If $C_0$ denotes the actual initial product column, define the corrected initial difference
$$
 W=(V_0-V_{-1})+(C_0-U)/\lambda.
$$
Then the actual difference at the final column is
$$
 \Delta_k=V_k-V_{k-1}=(-\lambda)^kG^{-k}W\pmod{y^9}.
 \tag{6}
$$

Let $d\ge3$ be the drop preceding this strip, and $v$ the width of the preceding strip. A newly exposed binary word $\eta$ begins 100, ends 00, and has its 1s separated by at least 3 positions. At its new rows $0\le i<d$,
$$
 W_i=\eta_i+\frac{\eta_i+\eta_{i-1}+\eta_{i-2}-1}{\lambda},
 \tag{7}
$$
where negative-index $\eta$'s are 0. At rows $d\le i\le8$, the old strip's endpoint product digit is 1 by (5); hence there is no correction and $W_i$ is inherited from its actual final difference in row $i-d$.

If $d=3,4,5$, the new word is respectively 100,1000,10000. At most six old rows are needed. Those are exactly
$$
 (-\lambda)^vG^{-v}
 (1+\alpha y^3+\beta y^4+\gamma y^5)\pmod{y^6},
$$
where $(\alpha,\beta,\gamma)$ is one of the complete six-row cases listed above. If the strip before that has width $w$, and $z=(-\lambda)^w$, the cases are
$$
 (z,-wz,\tbinom{w}{2}z),\qquad
 (-1/\lambda,z,-wz),\qquad
 (-1/\lambda,-1/\lambda,z),
$$
for preceding drops 3,4,5 respectively, and
$$
 (-1/\lambda,-1/\lambda,-1/\lambda),\quad
 (1,0,0),\quad(-1/\lambda,1,0),\quad(-1/\lambda,-1/\lambda,1)
$$
for larger preceding drops.

If $d=6,7,8$, only the universal first three preceding difference rows are inherited. Enumerate every binary new word of length $d$ that begins 100, ends 00, and has separated 1s. If $d\ge9$, there is no inherited row in the first nine, and it suffices to enumerate every length 9 binary prefix that begins 100 and has separated 1s. Discarding the suffix requirement in this last case only enlarges the set of possibilities.

These rules are implemented transparently in `g3_nine_row_cases.py`. A maximal-width strip of width $k$ has $1\le v,w\le k$. There are 343 raw cases for $k=5$, and 463 for $k=6$; after duplicate polynomial vectors are identified, there are 590 total distinct cases. For the final width 4 transition check, only the 32 cases $k=4,d=3,v\in\{3,4\}$ are needed.

## Exact analytic inequalities used by the certificates

As before let
$$
 Q(y)=G(y)^2-R^2y^2,\qquad P(y)=(1-y)^2Q(y)^2.
$$
The Fourier estimate above proves
$$
 \|\widehat{P/(G+\lambda z)}\|_1<35R^3.
$$
Applied to column differences this yields the same bound at every lattice cell. Set
$$
 H_n=[y^n]P(y)G(y)^{-k},\qquad
 f_n=[y^n]P(y)G(y)^{-k}W.
$$
At the final column, the negative-row boundary errors in rows 6,7,8 have respective modulus at most 2,1,0. Indeed, the polynomial's last coefficients are
$P_7=0,P_8=3-2R^2,P_9=2,P_{10}=1$; rows−1 and−2 vanish. Row 6 therefore receives only $2b_{-3}+b_{-4}$, which is at most 2 because these adjacent binary entries cannot both be 1. Row 7 receives only $b_{-3}$, and row 8 receives nothing. Thus every actual case necessarily satisfies
$$
 R^k|f_6|<35R^3+2,\qquad
 R^k|f_7|<35R^3+1,\qquad
 R^k|f_8|<35R^3.
 \tag{8}
$$

Each $f_n$ is an integer polynomial in $R^2,\lambda,\lambda^{-1}$. With $t=\cos(\arg\lambda)$, its squared absolute value is a polynomial in $R,t$: pair exponents using
$$
 \Re(\lambda^e\overline{\lambda}^{\,g})
 =R^{e+g}T_{|e-g|}(t).
$$
After multiplication by $R^{2k}$, every exponent of $R$ is nonnegative. Define the three integer polynomials
$$
 J_n(R,t)=R^{2k}|f_n|^2-(35R^3+e_n)^2,
 \quad(e_6,e_7,e_8)=(2,1,0).
$$
It is enough to prove that on every point of $[1,3]\times[-1,1]$, at least one $J_n$ is nonnegative. The necessary inequalities (8) are strict, so nonnegative certificates suffice, including at endpoints.

`certify_g3_nine_rows.py` expands these polynomials exactly and transforms them to tensor Bernstein form on the rectangle. It clears positive denominators and uses Python arbitrary-precision integer arithmetic throughout every acceptance test. Dyadic subdivision uses exact de Casteljau matrices, again with only positive denominator factors omitted. A rectangle is accepted when every Bernstein coefficient of at least one $J_n$ is nonnegative. The accepted rectangles cover the initial rectangle exactly; the subdivision process records every leaf.

The successful outputs are:

- `g3_nine_row_certificates.json`: all 590 distinct cases for maximal widths 5 and 6; no failed rectangles.
- `g3_width4_graph_certificates.json`: all 32 width 4/depth 3 cases whose predecessor width is 3 or 4; no failed rectangles.

`certify_g3_width4_graph.py` selects the latter cases and uses the same exact certification routine. These certificates are finite algebraic proofs of the stated inequalities; floating point sampling does not enter their acceptance.

## Final pairing contradiction

The earlier results exclude maximal widths at least 7. The nine-row certificates exclude maximal widths 5 and 6. Therefore every strip has width at most 4.

For each strip let its integer excess be
$$
 e=k-d,
$$
where $d$ is the drop immediately before it. Since $k\le4$ and $d\ge3$, positive excess is possible only for $(k,d)=(4,3)$, when it is exactly 1.

The width 4 certificates say that such a strip cannot be preceded by a strip of width 3 or 4. Its immediate predecessor consequently has width at most 2, and therefore excess at most $2-3=-1$. Pair every positive-excess strip with its immediate predecessor. These pairs are disjoint: each strip has one successor, and a predecessor of width at most 2 cannot itself be positive. Every pair has total excess at most 0; every remaining unpaired strip also has excess at most 0.

Apply this pairing to the cyclic sequence of strips in one period. It gives
$$
 0\ge\sum e=\sum k-\sum d=m-r>0,
$$
a contradiction. Hence $0<a<1$ is impossible. For $a\in\{0,1\}$, the coefficient recursion with constant term 1 makes every coefficient of $B$ an integer; the global nonnegativity bounds put it in $\{0,1\}$. This proves the stated G3 family.

This does not establish the full unfair dice conjecture, arbitrary four-term factors, or factors with two unrelated fractional coefficients.


## Reproduction and scope

The proof uses the following finite certificates. The case counts refer to distinct mathematical cases, except that the nine-row counts explicitly identify duplicate polynomial vectors before certification.

| Certificate | Cases | Accepted intervals or rectangles | Failed regions |
|---|---:|---:|---:|
| `g3_small_width_certificates.json` | 90 | 154 | 0 |
| `g3_nine_row_certificates.json` | 590 | 3493 | 0 |
| `g3_width4_graph_certificates.json` | 32 | 145 | 0 |

Run the following scripts from the directory containing the sources and certificates:

```bash
python certify_g3_widths.py
python certify_g3_nine_rows.py
python certify_g3_width4_graph.py
python audit_g3_certificates.py
python audit_g3_nine_row_certificates.py
```

The first script uses exact rational univariate Bernstein coefficients. The other two use exact integer tensor Bernstein coefficients and exact dyadic subdivision. NumPy arrays have `dtype=object`; their arithmetic therefore uses Python arbitrary-precision integers. No numerical tolerance, approximate root, or floating point optimization is used to accept a region. The helper `g3_nine_row_cases.py` is required by the latter scripts. `audit_g3_certificates.py` independently reconstructs the univariate filter coefficients and checks all 90 cases and 154 intervals. `audit_g3_nine_row_certificates.py` imports neither certificate generator: it independently reconstructs the case list, powers of $G^{-1}$, ordered-pair expansions of squared moduli, and direct Bernstein coefficients on every saved rectangle. It checks all 622 distinct bivariate cases and 3,638 rectangles, exact coverage, and nonnegativity. Both independent audits completed successfully.

The inequalities proved by the certificates imply a strict contradiction because the Wiener bound is strictly below $35R^3$. Thus nonnegative Bernstein coefficients suffice; strict positivity at every point is unnecessary.

The theorem concerns one potentially fractional coefficient adjoining the fixed Boolean pattern $1+X^m+X^{2m}$. It does not cover an arbitrary four-term support, two independently fractional coefficients, or the complete unfair dice conjecture. In particular, this finite verification has a fixed size because nine rows depend on at most two predecessor widths once the maximal width is bounded. No claim is made that arbitrary factors admit a comparable finite reduction.

### Source of the underlying method

Alessandro Baravelli, *The unfair 0–1 polynomial conjecture for trinomial factors*, version 2, [Hexagon 2611.00674v2](https://hexagonmath.org/2611.00674v2); associated [proof repository](https://github.com/esonde/unfair-polynomials-conjecture). The proof here is a mathematical adaptation and separate computer-assisted argument. It is not included in that Lean development, and no claim of a fresh Lean kernel build is made.
