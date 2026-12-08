# A structural continuation: three forced blocks for an arbitrary geometric sum

**Date:** 7 December 2026. **Status:** An elementary lemma proved below. This is not a proof of the unfair dice conjecture for the whole family described here; no general Fourier bound or final strip-counting obstruction is asserted.

Let $q\ge3$, $0<r<m$, and
$$
 G_q(y)=1+y+\cdots+y^{q-1},\qquad
 A(X)=G_q(X^m)+aX^r.
$$
Suppose $A,B$ are monic with nonnegative real coefficients, $AB$ is binary, and $0<a<1$. Remove a monomial from $B$. As in the complete $q=3$ proof, every coefficient of $B$ is in $[0,1]$, $b_0=1$, and $a$ is an algebraic integer.

Define the coefficient arrays
$$
 b_{i,j}=b_{im+jr},\qquad c_{i,j}=c_{im+jr}.
$$
Their recurrence is
$$
 \sum_{h=0}^{q-1}b_{i-h,j}+a b_{i,j-1}=c_{i,j}\in\{0,1\}.
 \tag{1}
$$
The same bottom-boundary construction produces a periodic sequence of strips. Each drop depth is at least $q$, and the strip widths and drop depths in one period sum to $m$ and $r$, respectively. In every strip, number its initial bottom row 0 and its initial column 0; include the endpoint at the next drop among its steps $j=1,\ldots,k$.

## Lemma

Under these assumptions:

1. $0<a<1/q$.
2. On every strip, all the first $3q$ product rows are 1 throughout its positive steps, including the endpoint:
   $$
   c_{i,j}=1\qquad(0\le i\le3q-1,\ 1\le j\le k).
   $$
3. The cofactor entries in rows $q$ and $2q$ obey
   $$
   b_{q,j}\ge1-2a>0,\qquad
   b_{2q,j}\ge1-3a>0.
   $$

## Proof of the drop geometry and the bound on $a$

A positive left entry contributes a quantity strictly between 0 and 1 in (1), so it cannot be the only nonzero summand. This ensures that the current bottom cannot move upward. At a drop, the newly exposed entries have zero left inputs. Their consecutive sums of length $q$ are binary. Induction from the new bottom shows that these entries are binary, start with 1, and have their 1s separated by at least $q$ positions. The last $q-1$ entries below the old bottom must be zero, because otherwise a unit contribution and the strictly positive fractional contribution from the old bottom would occur in the same product coefficient. Hence every drop depth is at least $q$. The newly exposed word begins with 1 followed by $q-1$ zeros.

The bottom function obeys $s(j+m)=s(j)-r$. The number of drops in one period is at most $r/q$; consequently a widest strip has width
$$
 k\ge\frac{qm}{r}>q.
$$
The $q-1$ rows immediately below the old bottom vanish through each strip's endpoint. Its bottom entry therefore satisfies
$$
 p_j:=b_{0,j}=1-a p_{j-1}>0,\qquad p_0=1.
$$
This forces the first $q$ product digits to be 1. In the quotient ring $\mathbb R[y]/(y^q)$, the initial cofactor column is 1 and the subsequent columns satisfy
$$
 G_qV_j+aV_{j-1}=G_q.
$$
Their consecutive differences are
$$
 V_j-V_{j-1}=(-a)^jG_q^{-j}\pmod{y^q}.
$$
Since $G_q=(1-y^q)/(1-y)$,
$$
 [y^{q-1}]G_q^{-j}=(-1)^{q-1}\binom{j}{q-1}.
$$
At step $q$ of the widest strip, summing these differences gives
$$
 b_{q-1,q}=a^{q-1}-qa^q=a^{q-1}(1-qa)\ge0.
$$
Thus $a\le1/q$. Equality would make $a$ a rational noninteger algebraic integer, which is impossible. This proves $a<1/q$.

## The second block of product rows

On any strip, $1-a\le p_j\le1$. Put $u_j=b_{1,j}$, so $u_0=0$. Subtracting the first two product equations gives
$$
 u_j=a(p_{j-1}-u_{j-1}).
$$
Using nonnegativity, $u_j\le a$, and hence
$$
 u_j\ge a(1-2a)>0
$$
for every positive step; at the first step it is exactly $a$. A positive entry in row 1 contributes to product row $q$, so $c_{q,j}=1$. The product equation in row $q-1$ gives
$\sum_{i=0}^{q-1}b_{i,j}\le1$. Therefore
$$
 b_{q,j}=1-\sum_{i=1}^{q-1}b_{i,j}-a b_{q,j-1}
 \ge p_j-a\ge1-2a>0.
$$
This positive entry forces all product rows $q,\ldots,2q-1$ to be 1.

## The third block of product rows

Subtract the equations in rows $q$ and $q+1$:
$$
 b_{q+1,j}=b_{1,j}
          +a(b_{q,j-1}-b_{q+1,j-1}).
 \tag{2}
$$
For $j\ge2$, the preceding column has $b_{q,j-1}\ge1-2a$. Its row $q+1$ equation implies
$b_{q+1,j-1}\le1-b_{q,j-1}\le2a$. Hence
$$
 b_{q+1,j}\ge2a(1-3a)>0,
$$
because $a<1/q\le1/3$.

At the first step, (2) reads
$$
 b_{q+1,1}=a(1+b_{q,0}-b_{q+1,0})\ge0.
$$
If this is zero, then $b_{q,0}=0$ and $b_{q+1,0}=1$. The initial product equation in row $q+2$ forces $b_{q+2,0}=0$. The first-step bottom $q$-tuple is
$(1-a,a,0,\ldots,0)$. Consequently $b_{q,1}=1-a$, and the already forced product equation in row $q+2$ gives $b_{q+2,1}=a>0$. The use of row $q+2$ within the second forced block is legitimate because $q\ge3$.

Thus either $b_{q+1,j}$ or $b_{q+2,j}$ is positive at every positive step. Each contributes to product row $2q$, so $c_{2q,j}=1$. The row $2q-1$ equation gives
$\sum_{i=q}^{2q-1}b_{i,j}\le1$, whence
$$
 b_{2q,j}=1-\sum_{i=q+1}^{2q-1}b_{i,j}-a b_{2q,j-1}
 \ge b_{q,j}-a\ge1-3a>0.
$$
This forces product rows $2q,\ldots,3q-1$ to be 1, proving the lemma. Every step uses only nonnegativity and the vanishing rows below the old bottom, so the endpoint at the next drop is included.

## What this provides and what remains

The $q=3$ proof uses these nine rows to retain two predecessor strips in a finite list of possible initial differences. The lemma supplies $3q$ forced rows for every $q\ge3$, with a lower bound $q$ on drop depth and the stronger coefficient restriction $a<1/q$. It therefore supplies a concrete analogous starting point for a Fourier and finite-transition argument.

It does not supply the remaining analytic bound, a bound on the largest width strong enough to make that transition analysis effective, or a proof that the surviving transitions have nonpositive total width minus depth. Those are additional tasks. The complete family theorem in the accompanying proof is only for $q=3$.
