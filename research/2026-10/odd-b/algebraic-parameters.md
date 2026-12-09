# Integral parameters and negative-binomial truncations

## 1. A finite factorization forces $a$ to be an algebraic integer

Write
$$
F_a(x)=1+ax^b+x^k,\qquad 0<b<k,
$$
and suppose
$$
F_a(x)Q(x)=C(x),
\qquad Q\ge0,\qquad C\in\{0,1\}[x],\qquad C\ne0.
\tag{1}
$$
After removing a power of $x$, assume $Q(0)=C(0)=1$.

### Proposition 1 — Integrality obstruction

Under (1),
$$
\boxed{a\text{ is an algebraic integer}.}
\tag{2}
$$

**Proof.** The polynomial $C$ is monic with integer coefficients, so every root of $C$ is an algebraic integer. Every root of the monic factor $F_a$ is therefore an algebraic integer. Its coefficients, being elementary symmetric functions of those roots, are algebraic integers. In particular, its coefficient $a$ is an algebraic integer. $\square$

This uses neither oddness nor any recurrence estimate.

Consequently, suppose an exceptional value of $a$ is a root of an irreducible primitive polynomial
$$
m(t)\in\mathbf Z[t]
$$
normalized to have positive leading coefficient. Then
$$
\boxed{
\operatorname{lc}(m)>1
\quad\Longrightarrow\quad
\text{this entire parameter branch cannot yield a finite factorization.}
}
\tag{3}
$$

In particular, **every rational $a\in(0,1)$ is excluded**, not just $a=\tfrac12$.

The primitive irreducible qualification is essential. A nonmonic polynomial can contain a monic factor; one must apply (3) to its irreducible factors, not merely inspect the leading coefficient of the whole gcd.

### A uniform reduction to $0<a<\tfrac12$

There is also an elementary reduction that does not depend on the residue-lane classification.

By reversal, take the middle exponent to be
$$
h=\min(b,k-b).
$$
The case $k=2h$ reduces by residue splitting to the elementary middle-exponent-$1$ case. Otherwise $2h<k$.

For the reversed or original factor $1+ax^h+x^k$, coefficient comparison gives
$$
q_h=1-a,\qquad q_{2h}=1-a+a^2,\qquad q_k=0.
$$
Hence
$$
q_{k+h}=a,
\qquad
q_{k+2h}=1-a^2-(1-a+a^2)=a(1-2a).
$$
Nonnegativity forces $a\le\tfrac12$, and Proposition 1 excludes equality. Thus any remaining counterexample must have
$$
\boxed{
0<a<\frac12,\qquad a\text{ an irrational algebraic integer}.
}
\tag{4}
$$

## 2. The exact criterion at an exceptional zero

Freeze a digit prefix $c_0,\ldots,c_N$, and define its coefficient polynomials by
$$
p_n(t)=c_n-tp_{n-b}(t)-p_{n-k}(t),
\qquad p_n=0\quad(n<0).
\tag{5}
$$
At the parameter $a$, we have $q_n=p_n(a)$.

Suppose $c_N=0$. Nonnegativity gives
$$
p_N(a)=p_{N-b}(a)=p_{N-k}(a)=0.
\tag{6}
$$

If both preceding polynomials vanish identically, this is a structural zero. Otherwise define
$$
G_N(t)=\gcd_{\mathbf Q[t]}
\bigl(p_{N-b}(t),p_{N-k}(t)\bigr),
\tag{7}
$$
removing factors $t$ and $t-1$, since $a\notin\{0,1\}$.

Let $m_a$ be the primitive minimal polynomial of $a$. Then
$$
\boxed{m_a\mid G_N.}
\tag{8}
$$

Combining this with Proposition 1 gives:

### Proposition 2 — Arithmetic pruning of exceptional zeros

An exceptional zero can belong to a finite factorization only if $G_N$ has a **monic irreducible factor** with a real root $a\in(0,\tfrac12)$ at which the preceding coefficient string is nonnegative.

Every other irreducible factor can be discarded immediately, without following its continuation.

Your supplied checker already computes and factors the anchor gcd and separately follows its algebraic roots. The new observation is that the nonmonic irreducible factors do not need that continuation at all.

This is a global polynomial obstruction, not a local sign claim: a discarded parameter might admit a long feasible prefix, but it cannot admit a finite polynomial cofactor.

## 3. A symbolic exclusion theorem for all negative-binomial truncations

There is a useful way to prove the absence of admissible monic factors **without factoring or using Sturm sequences**.

### Lemma 3 — Closed-unit-disk exclusion

Let
$$
G(t)=\sum_{j=0}^{r}\gamma_j(-t)^j\in\mathbf Q[t],
\qquad
0<\gamma_0\le\gamma_1\le\cdots\le\gamma_r.
\tag{9}
$$
Then $G$ has no algebraic-integer root in $(0,1)$.

**Proof.** Put
$$
H(z)=G(-z)=\sum_{j=0}^{r}\gamma_jz^j.
$$
We first show that every root of $H$ has modulus at most $1$.

Multiplication by $1-z$ gives
$$
(1-z)H(z)
=
\gamma_0+
\sum_{j=1}^{r}(\gamma_j-\gamma_{j-1})z^j
-\gamma_rz^{r+1}.
\tag{10}
$$
If $|z|>1$ and $H(z)=0$, then
$$
\begin{aligned}
\gamma_r|z|^{r+1}
&\le
\gamma_0+
\sum_{j=1}^{r}(\gamma_j-\gamma_{j-1})|z|^j\\
&\le
|z|^r\left(
\gamma_0+\sum_{j=1}^{r}(\gamma_j-\gamma_{j-1})
\right)\\
&=\gamma_r|z|^r,
\end{aligned}
$$
a contradiction.

Thus every root of $G$ also has modulus at most $1$.

Now suppose $a\in(0,1)$ is an algebraic integer and $G(a)=0$. Every conjugate $a_1=a,a_2,\ldots,a_d$ is a root of $G$, so
$$
|a_i|\le1\quad\text{for all }i,
\qquad |a_1|<1.
$$
But
$$
0<
\left|N_{\mathbf Q(a)/\mathbf Q}(a)\right|
=
\prod_{i=1}^{d}|a_i|
<1,
$$
whereas the norm of a nonzero algebraic integer is a nonzero integer. Contradiction. $\square$

### Application to the universal packet family

Recall
$$
U_{j,r}(t)
=
\sum_{\ell=0}^{r}
\binom{j+\ell}{j}(-t)^\ell,
\qquad j,r\ge0.
\tag{11}
$$
For fixed $j$, the coefficients
$$
\binom{j+\ell}{j}
$$
are nondecreasing in $\ell$. Therefore Lemma 3 immediately gives
$$
\boxed{
U_{j,r}(a)\ne0
\quad
\text{for every algebraic integer }a\in(0,1),
\text{ uniformly in }j,r.
}
\tag{12}
$$

This includes arbitrarily high shape parameters and arbitrarily long truncations. It is not a bounded-degree computation.

The same argument applies to any polynomial of the form (9), and therefore to products of such polynomials. In particular, if an anchor gcd satisfies
$$
G_N(t)\mid
t^u(1-t)^v
\prod_{\nu=1}^{s}U_{j_\nu,r_\nu}(t),
\tag{13}
$$
then the exceptional configuration is impossible in a finite factorization.

More generally, the packet factors in (13) may be replaced by any rational polynomials whose roots are all in the closed unit disk.

Thus we have a genuine uniform conclusion:

$$
\boxed{
\text{Packet-type exceptional factors cannot support a finite counterexample.}
}
\tag{14}
$$

No approximation in $a$, no small-parameter assumption, and no bound on the packet indices is required.

## 4. What the exact exceptional factors actually look like

I instrumented the supplied exact checker to record the primitive irreducible factors appearing at algebraic branch points. I then reran it with the integrality filter: nonmonic factors were discarded using Proposition 1, while any monic factor would have retained the original exact algebraic continuation.

The following five runs completed:

| $(b,k)$ | Exceptional primitive irreducible factors encountered | Exceptional branch-point encounters |
|---|---|---:|
| $(3,5)$ | None | 0 |
| $(5,7)$ | $2t-1$ | 5 |
| $(5,11)$ | $2t-1,\ 3t-1$ | 19 |
| $(5,19)$ | $2t-1,\ 3t-1$ | 41 |
| $(7,9)$ | $2t-1,\ 3t-1,\ 15t^3-10t^2+4t-1$ | 73 |

The counts include repeated encounters with the same factor on different branches. All generic branches died in these runs, and **no monic exceptional factor required continuation**.

The cubic is also covered directly by Lemma 3:
$$
-\bigl(15t^3-10t^2+4t-1\bigr)
=
1-4t+10t^2-15t^3,
$$
whose coefficient magnitudes satisfy
$$
1<4<10<15.
$$
Thus its exclusion can be proved symbolically without even invoking its irreducibility.

[Audit code, unchanged underlying checker, and results](../algebraic-exception-audit/) · [Exact-run results](../algebraic-exception-audit/algebraic_exception_audit_results.json)

The audit wrapper is **not an independent checker**; it adds the proved integrality filter to your existing engine. These finite runs support the arithmetic approach but do not establish the required gcd structure for arbitrary odd $b$.

## 5. How to retain every remaining algebraic zero exactly

Suppose a monic irreducible factor survives. Write it as
$$
m(t)=t^d+m_{d-1}t^{d-1}+\cdots+m_0,
$$
choose its relevant real root $a$, and work in
$$
K=\mathbf Q[t]/(m),\qquad \alpha=t\bmod m.
\tag{15}
$$
Fix the real embedding
$$
\sigma:K\hookrightarrow\mathbf R,\qquad \sigma(\alpha)=a.
$$

Reduce every coefficient polynomial:
$$
u_n=p_n\bmod m.
$$
Because $m$ is monic, the representatives obtained from the recurrence can be kept in $\mathbf Z[t]$ with degree less than $d$. The recurrence is exactly
$$
u_n=c_n-\alpha u_{n-b}-u_{n-k}.
\tag{16}
$$

There is no distinction between an “accidental numerical zero” and an exact zero:
$$
\boxed{
p_n(a)=0
\iff
m\mid p_n
\iff
u_n=0\text{ in }K.
}
\tag{17}
$$

For a feasible prefix, set
$$
s_n=\alpha u_{n-b}+u_{n-k}.
$$
Then the complete transition rule is
$$
\begin{array}{ll}
\sigma(s_n)>1:
&\text{the branch is impossible},\\[1mm]
0<\sigma(s_n)\le1:
&c_n=1,\quad u_n=1-s_n,\\[1mm]
s_n=0:
&u_{n-b}=u_{n-k}=0,\quad u_n=c_n\in\{0,1\}.
\end{array}
\tag{18}
$$
In the last line, the vanishing of both predecessors follows from their nonnegative real values and $a>0$.

This handles every exceptional zero without replacing it by a nearby generic parameter. Signs can be certified at the fixed real embedding using a rational isolating interval for $a$ and exact polynomial arithmetic.

It is the one-parameter version of retaining and reducing modulo the algebraic identities in Hare’s symbolic framework, rather than discarding exceptional components when a generic recurrence is obtained.

### Why this does not automatically give termination

After $m$ is fixed, a later zero condition
$$
m\mid p_n
$$
need not impose any new independent relation. Arbitrarily many polynomials can be multiples of the same $m$.

Also, a fixed number field does not imply a finite state space. For irrational $a$, the set
$$
\mathbf Z[a]\cap[0,1]
$$
is infinite: already the elements $u+va$, with $u,v\in\mathbf Z$, supply infinitely many values in that interval.

Therefore neither “the algebraic degree has become fixed” nor “we have accumulated many exact zero equations” proves that the branch must terminate.

## 6. The correction term in (23) must remain present

The same reduction applies to the operator identity. In $K$, put
$$
A=I+\alpha E_b,\qquad K_0=E_k,
$$
and, for odd $b$,
$$
\mathcal T_b
=
A^{b-1}-A^{b-2}K_0+\cdots+K_0^{b-1}.
$$
Then
$$
(A+K_0)\mathcal T_b=A^b+K_0^b.
$$
Writing $z_n=1-c_n$, we obtain exactly
$$
\boxed{
(A^b+K_0^b)u
=
\rho_b(\alpha)\mathbf1-\mathcal T_bz,
\qquad
\rho_b(\alpha)=\frac{(1+\alpha)^b+1}{2+\alpha}.
}
\tag{19}
$$

The zero constraints are retained as
$$
\boxed{
z_n=1
\Longrightarrow
u_n=u_{n-b}=u_{n-k}=0.
}
\tag{20}
$$

Thus exceptional configurations do not invalidate the residue-cycle identity. They contribute the explicit, signed term $\mathcal T_bz$.

What is not justified is deleting that term, or assigning it a definite sign merely because $z\ge0$.

### A concrete obstruction to a packet-by-packet argument

Each individual packet polynomial in (11) satisfies Lemma 3. But signed combinations do not preserve that property. For example,
$$
\begin{aligned}
U_{0,2}(t)+U_{1,1}(t)-U_{0,0}(t)
&=(1-t+t^2)+(1-2t)-1\\
&=t^2-3t+1.
\end{aligned}
\tag{21}
$$
The last polynomial has the algebraic-integer root
$$
a=\frac{3-\sqrt5}{2}\in\left(0,\frac12\right).
\tag{22}
$$
Its other root lies outside the unit disk.

This is **not** a counterexample to the trinomial theorem or an asserted feasible recurrence configuration. It shows precisely why the packet exclusion theorem cannot simply be applied term by term to the signed expression in (19).

A full proof must use the coupling between $z$ and the three exact zeros in (20) to prevent a surviving monic factor of this kind.

## 7. An exact global constraint on the surviving monic factors

There is a second way to retain all algebraic information, useful for testing any monic factor that survives the local gcd filter.

Let $a_1=a,\ldots,a_d$ be the conjugates of $a$, with monic minimal polynomial $m$. Define
$$
\mathcal N_m(x)
=
\prod_{i=1}^{d}(1+a_i x^b+x^k).
\tag{23}
$$
Equivalently,
$$
\boxed{
\mathcal N_m(x)
=
(-1)^d x^{bd}
m\!\left(-\frac{1+x^k}{x^b}\right).
}
\tag{24}
$$
This is a monic integer polynomial of degree $kd$, with constant coefficient $1$.

### Proposition 4 — Norm-polynomial constraint

Every factorization (1) satisfies
$$
\boxed{\mathcal N_m(x)\mid C(x)\quad\text{in }\mathbf Z[x].}
\tag{25}
$$

**Proof.** The recurrence shows that $Q\in\mathbf Q(a)[x]$. Conjugating
$$
F_aQ=C
$$
therefore shows that each $F_{a_i}$ divides $C$.

For $i\ne j$, a common root of $F_{a_i}$ and $F_{a_j}$ would satisfy
$$
(a_i-a_j)x^b=0.
$$
It cannot be zero, since both polynomials have constant term $1$. Thus the conjugate factors are pairwise coprime, so their product divides $C$.

The product is monic and integral; monic polynomial division then gives an integer quotient. $\square$

Consequently there is an $H\in\mathbf Z[x]$ such that
$$
C=\mathcal N_m H,
\qquad
Q=\frac{\mathcal N_m}{F_a}H.
\tag{26}
$$

Conversely, an integer $H$ satisfying
$$
\mathcal N_m H\in\{0,1\}[x],
\qquad
\frac{\mathcal N_m}{F_a}H\ge0
\tag{27}
$$
would produce the prohibited factorization.

This is an exact global formulation of what remains after fixing $m$. In particular, one must not assume $H\ge0$, or transfer nonnegativity of $Q$ to its Galois conjugates.

A useful immediate filter follows: every conjugate trinomial must have no positive real root, since it divides $C$. For example, any real conjugate $a_i\le-2$ is impossible, because
$$
F_{a_i}(0)=1,\qquad F_{a_i}(1)=2+a_i\le0.
$$
This excludes additional monic factors, but not all of them.

## 8. The precise universal statement still needed

The earlier symbolic nonvanishing lemma gives an effective bound
$$
M=(b-1)(k+b)
$$
such that
$$
p_n(t)\not\equiv0\qquad(n\ge M)
\tag{28}
$$
for every digit string with $c_0=1$, when $(b,k)=1$.

For completeness, its key coefficient is obtained by choosing
$$
j\in\{0,\ldots,b-1\},\qquad jk\equiv n\pmod b,
\qquad i=\frac{n-jk}{b}.
$$
For $n\ge M$, $i\ge j$, and
$$
[t^i]p_n(t)
=
(-1)^i
\sum_{\ell=0}^{j}
(-1)^\ell
\binom{i+\ell}{\ell}c_{(j-\ell)k}.
\tag{29}
$$
The last term has magnitude $\binom{i+j}{j}$, because $c_0=1$, and strictly dominates all preceding terms together. This proves (28).

Now any finite cofactor has an eventual zero tail. At a sufficiently late zero product digit $N$, both $p_{N-b}(a)$ and $p_{N-k}(a)$ vanish, while their symbolic polynomials are nonzero by (28). Therefore **every counterexample must pass through a genuinely exceptional anchor gcd containing the monic minimal polynomial of $a$**.

A sufficient uniform conclusion would consequently be:

> For every odd $b$, every coprime $k>b$, and every feasible prefix preceding its first nonstructural zero product digit, the anchor gcd has no monic irreducible factor with an admissible real root $a\in(0,\tfrac12)$.

Proving that the relevant gcds divide products of the packet factors in (13) would establish this conclusion. A weaker factor-by-factor argument excluding all remaining monic factors would also suffice.

**I have not established that statement uniformly.** The calculations above verify it for the exceptional factors encountered in the five completed runs, and Lemma 3 proves it for the entire packet class. Neither result proves that the signed, coupled zero configurations in (19)–(20) always stay within that class.

The resulting progress is therefore:

$$
\boxed{
\begin{gathered}
\text{All nonintegral exceptional parameters are excluded uniformly.}\\
\text{All closed-unit-disk packet factors are excluded symbolically.}\\
\text{Remaining exceptions must carry a viable monic irreducible factor}\\
\text{with a conjugate outside the unit disk.}
\end{gathered}}
$$

That is a substantial restriction on (21)–(24), but it is **not yet a complete uniform elimination of the exceptional algebraic configurations**, and hence not yet a proof for all odd $b$.
