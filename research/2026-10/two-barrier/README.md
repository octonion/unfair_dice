# The two-barrier condition and Boolean factors

These arguments come from the October “Unfair Dice Conjecture Proof” discussion of Kogler’s twin factorization. They prove two sufficient conditions for fairness. The general two-barrier assertion remains open in the discussion.

Let $A=\sum a_ix^i$ and $B=\sum b_jx^j$ have nonnegative real coefficients, with both endpoint coefficients in each factor equal to one. Assume $m=\deg A<n=\deg B$ and $C=AB$ is Boolean. If a coefficient is fractional, take the first such index $h$. All coefficients are at most one, and the interior terms in the convolution at $h$ are nonnegative integers. Thus $a_h+b_h=1$, with both summands strictly between zero and one. In particular $h<m$. Conversely, if both factors are Boolean, $a_i=b_i=1$ at an interior index is impossible because $[x^i]C\ge2$. Hence $a_i b_i=0$ for every $1\le i<m$ is equivalent to fairness.

For $F^*(x)=x^{\deg F}F(1/x)$ put $Q=AB^*=\sum q_i x^i$. Then $QQ^*=CC^*$. Evaluation at one and comparison of the central coefficient give
$$
\sum q_i=C(1)=N,\qquad \sum q_i^2=N.
$$
All $q_i$ are algebraic integers because $A$ and $B$ are monic factors of the monic integer polynomial $C$. If $Q$ is Boolean, a first fractional index is impossible because $q_n=\sum a_i b_i\ge1+a_hb_h>1$.

## A totally real field

More generally, suppose $q_1,\ldots,q_s$ are algebraic integers in a totally real field $K$ of degree $d$ and $\sum q_i^2=\sum q_i$. Put $u_i=2q_i-1$. It is a nonzero algebraic integer since $1/2$ is not integral. Its nonzero integer norm and the arithmetic–geometric mean inequality give
$$
\frac1d\sum_{\sigma:K\hookrightarrow\mathbb R}\sigma(u_i)^2
\ge |N_{K/\mathbb Q}(u_i)|^{2/d}\ge1.
$$
But $\sum u_i^2=s$. Taking traces forces equality at every index, so every conjugate square is one. Consequently every $q_i$ is zero or one. Applying this to the coefficients of $Q$ proves fairness when its coefficient field is totally real. The [later coefficient-field note](../../arithmetic/coefficient_fields.md) gives a different proof using the support size.

## A support-size condition

Write $S=\operatorname{supp}A$ and $T=\operatorname{supp}B$. Positivity gives $\operatorname{supp} C=S+T$ and $\operatorname{supp}Q=n+(S-T)$. By Cauchy–Schwarz on the nonzero coefficients, $N^2\le |S-T|N$, with $N=|S+T|$. If $|S-T|\le|S+T|$, equality forces every positive $q_i$ to be one. Thus both factors are Boolean. The hypothesis holds whenever either support is symmetric about its midpoint.

## Two obstructions to extending the proofs

For $A=1+tx+x^3$ and $B=1+(1-t)x+x^5$, $0<t<1$, the coefficients at both barrier degrees 3 and 5 are one and every product coefficient is in $[0,1]$. The product coefficient at degree 2 is $t(1-t)$. Thus the barrier degrees and coefficient bounds alone allow an overlapping fractional pair.

Let $\alpha$ be the real root in $(0,1/2)$ of $P(x)=x^3+2x^2+x-1$. The positive algebraic integers $(1,\alpha,\alpha^2,2-\alpha-\alpha^2,1)$ have sum four. The sum of their squares minus four is $2(\alpha-1)P(\alpha)=0$, yet the fourth entry exceeds one. This example shows where the totally real hypothesis enters the moment argument.

Run `python verify.py` with SymPy to check the two polynomial examples and the twin and support identities on finite Boolean factors.
