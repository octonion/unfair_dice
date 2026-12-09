# October bounds for permutation-fair dice

## 1. A sharper exponential lower bound

(Proved strengthening)

**Theorem.** Let $k_1,\ldots,k_n$ be the numbers of faces of $n$ permutation-fair dice, ordered so that

$$
k_1\leq k_2\leq\cdots\leq k_n.
$$

Then, for every $1\leq r\leq n$,

$$
\boxed{
\prod_{i=1}^{r}k_i
\geq
\prod_{\substack{p\leq r\\p\ \mathrm{prime}}}
p^{r-p+1}.
}
\tag{1}
$$

In particular, as $r\to\infty$,

$$
\boxed{k_r\geq \exp\left((\tfrac12+o(1))r\right).}
\tag{2}
$$

Consequently, for every fixed $0<\varepsilon<1$, at least $(1-\varepsilon)n$ dice have

$$
\boxed{
k_i\geq
\exp\left((\tfrac{\varepsilon}{2}+o(1))n\right).
}
\tag{3}
$$

This replaces the unspecified exponential constant in the paper's Theorem 4.1 by an explicit asymptotic constant.

### Proof

The authors establish that for each prime $p\leq n$, at most $p-1$ dice can have face counts not divisible by $p$. Otherwise, choosing $p$ such dice would contradict the divisibility of their product by $p!$.

Apply this observation to the $r$ dice with the fewest faces.

For every prime $p\leq r$, at least $r-p+1$ of their face counts are divisible by $p$. Therefore

$$
v_p\left(\prod_{i=1}^{r}k_i\right)\geq r-p+1.
$$

Multiplying over primes proves (1).

Taking logarithms gives

$$
\begin{aligned}
\sum_{i=1}^{r}\log k_i
&\geq
\sum_{p\leq r}(r-p+1)\log p\\
&=\frac{r^2}{2}+o(r^2),
\end{aligned}
$$

where the final equality follows from the prime number theorem and partial summation.

Since $k_i\leq k_r$ for $i\leq r$,

$$
r\log k_r\geq\frac{r^2}{2}+o(r^2),
$$

proving (2). Taking $r=\lfloor\varepsilon n\rfloor$ establishes (3).

A second consequence, by AM–GM, is the total-face lower bound

$$
\boxed{
\sum_{i=1}^{n}k_i
\geq n\exp\left((\tfrac12+o(1))n\right).
}
\tag{4}
$$

This is a more precise exponential lower bound on the total size of a permutation-fair collection.

## 2. Improving the quadratic lower-bound constant

A fivefold asymptotic improvement

**Theorem.** For permutation-fair dice with $n$ players,

$$
\boxed{
g(n)\geq
\left(\frac{1}{4\pi^2}-o(1)\right)(n-1)^2.
}
\tag{5}
$$

Numerically, the leading constant improves from $0.005$ to approximately $0.02533$.

This strengthening requires no new quadrature theorem. It comes from optimizing the number of paired thresholds in the authors' Lemma 4.6.

### Proof

Put $m=n-1$. The authors establish a coordinatewise endpoint estimate

$$
a_i\geq1-\delta_m,
\qquad
\delta_m=\frac{\pi^2}{(m+1)^2}.
$$

They then construct a nonnegative multi-affine test polynomial using $e$ disjoint pairs of coordinates and the $e$ interior nodes of a right-Radau quadrature formula.

Their calculation gives

$$
\mathbb E_w T(p)=\frac{P(1)}{(e+1)^2},
$$

and their endpoint estimate yields

$$
\frac{T(a)}{P(1)}
\geq1-\delta_m e(e+2).
$$

The argument remains valid whenever

$$
2e\leq m,
\qquad
\delta_m e(e+2)<1.
$$

Because every row contribution is nonnegative,

$$
w_KT(a)\leq\mathbb E_w T(p),
$$

so

$$
\boxed{
w_K\leq
\frac{1}
{(e+1)^2[1-\delta_m e(e+2)]}.
}
\tag{6}
$$

The paper takes $e=\lfloor m/10\rfloor$. Instead, take

$$
e=\left\lfloor\frac{m}{\pi\sqrt2}\right\rfloor.
$$

Then

$$
\delta_m e(e+2)=\frac12+o(1)
$$

and

$$
(e+1)^2=\frac{m^2}{2\pi^2}+o(m^2).
$$

Consequently,

$$
w_K\leq\frac{4\pi^2+o(1)}{m^2}.
$$

For a uniform $K$\-faced die, $w_K=1/K$, proving (5).

The same optimization actually proves the more general weighted statement: **the final atom of any monotone, positive, multi-affine cubature rule satisfying the authors' moment identities has weight at most $(4\pi^2+o(1))/m^2$.**

This is an analytic refinement within the authors' existing framework, rather than a new mechanism. The optimum quadratic constant remains undetermined.

### A further improvement using Bessel asymptotics

The preceding constant can be improved again by retaining the exact Radau node polynomial instead of replacing it with a first-order estimate.

Let $j_{0,1}\approx2.40482556$ be the first positive zero of $J_0$, and let $z_*\approx1.84118378$ be the first positive zero of $J_1'$.

**Stronger theorem.**

$$
\boxed{
g(n)\geq
\left(
\frac{J_1(z_*)^2}{j_{0,1}^2}
-o(1)
\right)(n-1)^2
}
$$

or numerically,

$$
\boxed{
g(n)\geq(0.05854336-o(1))(n-1)^2.
}
\tag{7}
$$

This improves the paper's asymptotic lower-bound coefficient by a factor of approximately **11.7**.

Here is the additional argument.

Let $\xi_D$ be the largest node of the $D$\-point Gaussian rule, where $D=\lfloor(m-1)/2\rfloor+1$. The paper's endpoint argument actually establishes $a_i\geq\xi_D$.

Writing $R_e(t)$ for the Radau interior-node polynomial normalized by $R_e(1)=1$, we can retain the exact product:

$$
\frac{T(a)}{P(1)}
\geq R_e(\xi_D)^2.
$$

The Radau polynomial satisfies

$$
R_e(t)=\frac{P_e^{(1,0)}(2t-1)}{e+1},
$$

where $P_e^{(1,0)}$ is a Jacobi polynomial. Thus, whenever all the Radau interior nodes are below $\xi_D$,

$$
\boxed{
K\geq
\left[P_e^{(1,0)}(2\xi_D-1)\right]^2.
}
\tag{8}
$$

This is a finite-dimensional inequality, valid for every admissible choice of $e$, not just an asymptotic estimate.

The classical Mehler–Heine limits for Legendre and Jacobi polynomials now give, on taking $e\sim cm$,

$$
m^2(1-\xi_D)\longrightarrow j_{0,1}^2
$$

and

$$
\frac{P_e^{(1,0)}(2\xi_D-1)}{m}
\longrightarrow
\frac{J_1(2cj_{0,1})}{j_{0,1}}.
$$

These limits are standard consequences of the endpoint Bessel asymptotics.

Choosing

$$
c=\frac{z_*}{2j_{0,1}}\approx0.38281
$$

ensures that the necessary nodes remain separated for sufficiently large $m$, and maximizes the resulting bound. Squaring establishes (7).

This is the strongest quantitative improvement I have obtained from the paper's quadrature argument.

## 3. Extension to partial permutation fairness

There is also a useful extension of the arithmetic theorem to the paper's notion of $(k,n)$\-fairness.

**Theorem.** Suppose a word on $n$ symbols has identical subsequence counts for every ordered pattern of $k$ distinct symbols, where $2\leq k\leq n$. Let its symbol multiplicities be

$$
c_1\leq c_2\leq\cdots\leq c_n.
$$

Then, for every $1\leq r\leq n$,

$$
\boxed{
\prod_{i=1}^{r}c_i
\geq
\prod_{\substack{p\leq\min(k,r)\\p\text{ prime}}}
p^{r-p+1}.
}
\tag{9}
$$

To prove this, fix a prime $p\leq k$. Any ordered pattern on $p$ specified symbols can be extended to a $k$\-symbol pattern using $k-p$ additional symbols. Summing the equal counts of all such extensions shows that the restricted $p$\-symbol word is permutation-fair.

Therefore at most $p-1$ multiplicities are indivisible by $p$, and the argument establishing (1) applies.

For example, when $k\sim\alpha n$, with $0<\alpha\leq1$,

$$
\boxed{
\max_i c_i
\geq
\exp\left[
\left(\alpha-\frac{\alpha^2}{2}+o(1)\right)n
\right].
}
\tag{10}
$$

Thus even fairness for a fixed positive proportion of the possible pattern lengths forces exponentially many faces on some die.

## 4. The arithmetic bound is optimal for its method

There is an instructive limitation to Theorem 1.

The necessary conditions

$$
|S|!\mid\prod_{i\in S}k_i
\qquad(S\subseteq[n])
$$

alone cannot force a maximum face count asymptotically larger than $\exp(n/2)$.

Indeed, for each prime $p\leq n$, independently choose a uniformly random exceptional set $E_p\subseteq[n]$ of size $p-1$, and define

$$
b_i=\prod_{\substack{p\leq n\\i\notin E_p}}p.
$$

Every subset $S$ of size $r$ then satisfies

$$
v_p\left(\prod_{i\in S}b_i\right)
\geq\max(0,r-p+1)\geq v_p(r!).
$$

Thus all the factorial-divisibility conditions hold.

On the other hand, for every $i$,

$$
\mathbb E\log b_i
=
\frac1n\sum_{p\leq n}(n-p+1)\log p
=\frac n2+o(n).
$$

Independence across primes and a concentration inequality show that some choice of the exceptional sets satisfies, simultaneously for all $i$,

$$
\log b_i=\frac n2+o(n).
$$

Consequently, the exponent $1/2$ in the maximum-face arithmetic lower bound cannot be increased using only these subset divisibility conditions.

This explains why the paper's analytic positivity argument supplies genuinely additional information beyond divisibility.

## 5. A structural barrier for the Hahn construction

There is one more result worth recording.

**Proposition.** Any construction that builds $n$ equal-sided permutation-fair dice by repeatedly inserting a new symbol among $N_r$ identical copies of an $r$\-symbol equal-sided permutation-fair word must produce at least

$$
\boxed{
\prod_{r=2}^{n-1}\left\lfloor\frac r2\right\rfloor
=
\exp((1+o(1))n\log n)
}
\tag{11}
$$

faces per die.

**Proof.** At the stage adding symbol $r+1$, fairness forces a positive quadrature rule on the grid

$$
0,\frac1{N_r},\ldots,1
$$

which integrates every polynomial through degree $r$ exactly. This follows from the paper's Bernstein-polynomial insertion identities.

If the rule has $s$ distinct nodes, the polynomial

$$
H(t)=\prod_{j=1}^{s}(t-t_j)^2
$$

has zero quadrature sum but strictly positive integral. Hence $2s>r$, so

$$
N_r+1\geq s\geq\left\lfloor\frac r2\right\rfloor+1.
$$

Therefore $N_r\geq\lfloor r/2\rfloor$. Multiplication over successive stages proves (11).

This shows that **the paper's $2^{O(n\log n)}$ construction has the optimal exponent order within its repeated-copy insertion architecture**.

Reducing the general upper bound to $2^{O(n)}$ would require a substantially different construction, not merely better Hahn-polynomial weights.

---
