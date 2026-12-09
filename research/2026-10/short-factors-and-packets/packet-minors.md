# Mixed packet minors and a negative Toeplitz minor

## 1. A natural Pólya-frequency strengthening is false

Write Dvorsky’s packet magnitude as
$$
E_{J,c}
=
(-1)^c\left[
(1+a)^{-J-1}
-
\sum_{\ell=0}^{c-1}
(-1)^\ell\binom{J+\ell}{\ell}a^\ell
\right],
\qquad c\ge0,
\tag{1}
$$
where the sum is empty at $c=0$. The paper proves positivity and strict log-concavity in $c$, using
$$
E_{J,c}+E_{J,c+1}=\binom{J+c}{c}a^c.
$$
Its generating function is
$$
\sum_{c\ge0}E_{J,c}z^c
=
\frac{z(1-az)^{-J-1}+(1+a)^{-J-1}}{1+z}.
$$


A sequence is $\mathrm{PF}_\infty$ when its Toeplitz matrix has all minors nonnegative. This is a substantially stronger property than log-concavity.

For $J=2$, the generating function simplifies to
$$
\sum_{c\ge0}E_{2,c}z^c
=
\frac{1+(3a^2+a^3)z-a^3z^2}
{(1+a)^3(1-az)^3}.
\tag{2}
$$
Put $e_c=E_{2,c}$, and extend $e_c=0$ for $c<0$. Direct coefficient calculation gives
$$
\det
\begin{pmatrix}
e_2&e_1&e_0&0\\
e_3&e_2&e_1&e_0\\
e_4&e_3&e_2&e_1\\
e_5&e_4&e_3&e_2
\end{pmatrix}
=
-\frac{a^9}{(1+a)^6}<0.
\tag{3}
$$

For example, at $a=\tfrac12$, this determinant is $-1/5832$.

Thus:
$$
\boxed{(E_{2,c})_{c\ge0}\text{ is not even }\mathrm{PF}_4.}
$$

This rules out a proposed proof based on *unrestricted total positivity of all translates of an individual packet*. The obstruction occurs inside the original trinomial model, before introducing any extra delays.

It does **not** rule out total positivity of a differently indexed kernel.

## 2. The mixed packet kernel is strictly totally positive

Here is the positive result.

### Packet-depth total positivity

Fix $a>0$, and define $E_{J,c}$ by (1), including its natural $J=0$ extension. For every choice
$$
0\le J_1<\cdots<J_r,
\qquad
0\le c_1<\cdots<c_r,
$$
one has
$$
\boxed{
\det\bigl(E_{J_i,c_j}\bigr)_{i,j=1}^{r}>0.
}
\tag{4}
$$

In other words, **all orders of mixed minors are positive**, even though the Toeplitz minors in (3) need not be.

A useful explicit formula makes the structure visible. Define
$$
P_J(c):=(1+a)^{J+1}a^{-c}E_{J,c}.
$$
Then
$$
\boxed{
P_J(c)=
\sum_{\ell=0}^{J}
(1+a)^\ell\frac{c^{\overline{\ell}}}{\ell!},
}
\tag{5}
$$
where
$$
c^{\overline{\ell}}=c(c+1)\cdots(c+\ell-1),
\qquad c^{\overline0}=1.
$$

Thus, for example,
$$
P_0(c)=1,
$$
$$
P_1(c)=1+(1+a)c,
$$
$$
P_2(c)=1+(1+a)c+\frac{(1+a)^2}{2}c(c+1).
$$

Formula (5) also follows directly from the adjacent-packet identity in the paper:
$$
E_{J,c}=aE_{J,c-1}+E_{J-1,c},
$$
together with $E_{J,0}=(1+a)^{-J-1}$. After normalization,
$$
P_J(c)=P_J(c-1)+(1+a)P_{J-1}(c).
$$


For consecutive packet depths, we obtain an exact determinant rather than merely its sign:
$$
\boxed{
\det\bigl(E_{i,c_j}\bigr)_{i,j=0}^{r-1}
=
\frac{a^{c_0+\cdots+c_{r-1}}}
{(1+a)^r\prod_{i=0}^{r-1}i!}
\prod_{0\le i<j\le r-1}(c_j-c_i).
}
\tag{6}
$$

Indeed, $P_i(c)$ has degree $i$ and leading coefficient $(1+a)^i/i!$, so its evaluation determinant is a scaled Vandermonde determinant.

The proof of arbitrary mixed-minor positivity is contained in the more general theorem below.

**Important distinction:** this is an additional positivity structure, not the assertion that mixed total positivity and one-variable log-concavity are interchangeable. They concern different matrices.

## 3. A multiparameter extension: nested linear-factor packets

The one-parameter assumption is unnecessary.

Fix a sequence of positive numbers
$$
u_1,u_2,\ldots.
$$
For $r\ge1$, let
$$
F_r(t)=\prod_{i=1}^{r}(1+u_it)^{-1}.
$$
Write
$$
F_r(t)=\sum_{j\ge0}(-1)^j
h_j(u_1,\ldots,u_r)t^j
$$
as a Taylor series at zero, where
$$
h_j(u_1,\ldots,u_r)
=
\sum_{\substack{k_1+\cdots+k_r=j\\k_i\ge0}}
u_1^{k_1}\cdots u_r^{k_r}.
$$

Define the signed Taylor-remainder magnitude
$$
\mathcal E_{r,c}
=
(-1)^c\left[
F_r(1)-
\sum_{j=0}^{c-1}(-1)^j
h_j(u_1,\ldots,u_r)
\right].
\tag{7}
$$
This is a finite Taylor-remainder expression; no convergence of the infinite Taylor series at $t=1$ is being assumed.

### Theorem

For arbitrary positive $u_i$, the kernel
$$
(r,c)\longmapsto\mathcal E_{r,c},
\qquad r\ge1,\ c\ge0,
$$
is strictly totally positive:
$$
\boxed{
\det\bigl(\mathcal E_{r_i,c_j}\bigr)_{i,j=1}^{q}>0
}
\tag{8}
$$
whenever
$$
r_1<\cdots<r_q,\qquad c_1<\cdots<c_q.
$$

No ordering assumption on the parameters $u_i$ is needed.

### Proof

Put
$$
Z_r=\prod_{i=1}^{r}(1+u_i),
\qquad
\widehat{\mathcal E}_{r,c}=Z_r\mathcal E_{r,c}.
$$
Multiplying rows by positive numbers does not change signs of minors.

The remainder recurrence gives
$$
\sum_{c\ge0}\mathcal E_{r,c}z^c
=
\frac{
z\prod_{i=1}^{r}(1-u_i z)^{-1}+Z_r^{-1}
}{1+z}.
$$
Therefore
$$
\sum_{c\ge0}\widehat{\mathcal E}_{r,c}z^c
=
1+
z\frac{
\displaystyle\prod_{i=1}^{r}\frac{1+u_i}{1-u_i z}-1
}{1+z}.
\tag{9}
$$

Now telescope the product:
$$
\prod_{i=1}^{r}\frac{1+u_i}{1-u_i z}-1
=
(1+z)\sum_{s=1}^{r}
\frac{
u_s\prod_{i<s}(1+u_i)
}{
\prod_{i\le s}(1-u_i z)
}.
$$
Consequently,
$$
\widehat{\mathcal E}_{r,0}=1,
$$
and, for $c\ge1$,
$$
\boxed{
\widehat{\mathcal E}_{r,c}
=
\sum_{s=1}^{r}
w_s h_{c-1}(u_1,\ldots,u_s),
\qquad
w_s=u_s\prod_{i<s}(1+u_i)>0.
}
\tag{10}
$$

This is the required factorization: a positive weighted partial-sum operator applied to a complete-homogeneous kernel.

To see the latter kernel’s strict total positivity, consider
$$
H_{s,n}=h_n(u_1,\ldots,u_s).
$$
Interpret $H_{s,n}$ as the total weight of lattice paths from $(s,0)$ to $(1,n)$, with leftward steps of weight $1$ and upward steps at horizontal coordinate $i$ of weight $u_i$.

For increasing source indices and increasing sink heights, the path determinant is the sum of weights of vertex-disjoint path families. This is the standard Lindström–Gessel–Viennot mechanism for total positivity.

All summands are nonnegative, and at least one family exists: move vertically at each source to its assigned height, then horizontally left. Since both source coordinates and assigned heights increase, these paths are disjoint. Hence every such minor of $H$ is strictly positive.

Finally, (10) composes $H$ with the totally nonnegative partial-sum matrix
$$
L_{r,s}=\mathbf1_{\{s\le r\}}
$$
and positive diagonal weights. Cauchy–Binet gives nonnegative minors.

Strict positivity follows by selecting the intermediate indices $s_i=r_i$. When the selected columns include $c=0$, use the additional constant-column component and choose $s_1=0$, followed by $s_i=r_i$ for $i\ge2$. The corresponding Cauchy–Binet summand is strictly positive. This proves (8). $\square$

Taking every $u_i=a$ and $r=J+1$ recovers Dvorsky’s packets and proves (4).

### Why this extension matters

Suppose the short part has the form
$$
G(y)=\prod_{\ell=1}^{d}(1+u_\ell y),
\qquad u_\ell>0,
$$
and consider
$$
A(x)=G(x^2)+x^k.
$$
The exact formal expansion is
$$
\frac1{G(x^2)+x^k}
=
\sum_{J\ge0}
(-1)^Jx^{kJ}G(x^2)^{-J-1}.
\tag{11}
$$

Each $G(y)^{-J-1}$ is obtained by repeating the same block of $d$ positive parameters. Its Taylor-remainder packets are therefore a subsequence of the strictly totally positive kernel in (8).

So we now have an exact higher-order positivity theorem for the packet building blocks of a genuine multiparameter extension—not just for the original trinomial.

## 4. What total positivity actually gives the anchors

The immediate consequence is a precise bound on zero contacts.

Let
$$
r_1<\cdots<r_q
$$
be fixed packet depths, and let
$$
f(c)=\sum_{i=1}^{q}\gamma_i\mathcal E_{r_i,c}.
$$
If $f$ vanishes at $q$ distinct coefficient indices, then the corresponding evaluation matrix has positive determinant. Hence
$$
\boxed{
f(c_1)=\cdots=f(c_q)=0
\quad\Longrightarrow\quad
\gamma_1=\cdots=\gamma_q=0.
}
\tag{12}
$$

Thus a nonzero combination of $q$ packet profiles cannot have $q$ distinct zero samples.

There is also the usual variation-diminishing consequence on every finite collection of samples: forming a linear combination through this kernel cannot increase the number of sign changes of its coefficient vector. Here only finite matrices are needed; no infinite-operator extension is being assumed.

But **zero contacts, not just sign changes, are the relevant issue for our conjecture**. A nonnegative sequence such as
$$
1,0,1,0,1,0,1
$$
has many zero contacts and no sign changes. Ordinary variation diminution alone does not forbid it.

That is why the nonsingularity statement (12) is more directly relevant than the slogan “the kernel is variation diminishing.”

There is a useful version that includes a constant background. For the first $q$ one-parameter packets, any profile
$$
f(c)=s+\sum_{J=0}^{q-1}\gamma_JE_{J,c}
$$
has the form
$$
f(c)=s+a^cP(c),
\qquad \deg P\le q-1,
$$
by (5). For $0<a<1$ and $s\ne0$,
$$
\frac{d^q}{dc^q}\bigl(a^{-c}f(c)\bigr)
=
s(-\log a)^q a^{-c}\ne0.
$$
Repeated Rolle’s theorem therefore shows that $f$ has at most $q$ distinct real zeros.

This is a rigorous multi-anchor exclusion principle **when the actual profile belongs to that controlled finite-dimensional family**.

The qualification is essential. We have not yet shown that the general unfair-factorization profile has such a representation with sufficiently few components.
