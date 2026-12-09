# Strict log-concavity on individual multinomial fibers

For
$$
A(x)=1+ax^p+bx^q+x^k,
$$
write
$$
K(i,j,\ell)
=
\frac{(i+j+\ell)!}{i!\,j!\,\ell!}\,a^i b^j,
\qquad d=i+j+\ell.
$$
Thus
$$
[x^N]\frac1A
=
\sum_{pi+qj+k\ell=N}(-1)^dK(i,j,\ell).
$$

### Fiber log-concavity theorem

Let $\nu=(i,j,\ell)\in\mathbf Z_{\ge0}^3$, and let
$$
v=(r,s,t)\in\mathbf Z^3\setminus\{0\},
\qquad
\nu-v,\nu+v\in\mathbf Z_{\ge0}^3.
$$
If $v$ has at least one positive and at least one negative component, then, for $a,b>0$,
$$
\boxed{K(\nu)^2>K(\nu-v)K(\nu+v).}
\tag{1}
$$

Consequently, if $v$ is a nonzero direction in the fiber
$$
pr+qs+kt=0,
$$
then $v$ necessarily has mixed signs because $p,q,k>0$. Hence **$K$ is strictly log-concave in every lattice direction of every fiber**, for every $p,q,k,N$. No finite-range hypothesis is needed.

The proof is elementary.

Set
$$
F(n,m):=\frac{(n-m)!(n+m)!}{(n!)^2},
\qquad 0\le m\le n.
$$
Put
$$
m_1=|r|,\quad m_2=|s|,\quad m_3=|t|,
$$
$$
M=m_1+m_2+m_3,\qquad
R=|r+s+t|,\qquad
D=i+j+\ell.
$$
The powers of $a,b$ cancel in the midpoint ratio, and direct calculation gives
$$
\frac{K(\nu)^2}{K(\nu-v)K(\nu+v)}
=
\frac{F(i,m_1)F(j,m_2)F(\ell,m_3)}
     {F(D,R)}.
\tag{2}
$$
Thus it suffices to prove
$$
G(\nu):=
\sum_{\alpha=1}^3\log F(\nu_\alpha,m_\alpha)
-\log F(D,R)>0.
\tag{3}
$$

The exact recurrence
$$
\frac{F(n+1,m)}{F(n,m)}
=
\frac{(n+1-m)(n+1+m)}{(n+1)^2}
=
1-\frac{m^2}{(n+1)^2}
\tag{4}
$$
is the key.

If $R=0$, (3) is immediate: every $F(n,m)\ge1$, and at least one is $>1$.

Assume $R>0$. Let
$$
I=\{\alpha:m_\alpha>0\},\qquad h=|I|\le3.
$$
Because the components of $v$ have mixed signs,
$$
M-R=2\min\left\{
\sum_{v_\alpha>0}v_\alpha,\,
\sum_{v_\alpha<0}(-v_\alpha)
\right\}\ge2.
\tag{5}
$$
Also $\nu_\alpha\ge m_\alpha$, so $D\ge M$.

Now increase one coordinate $\nu_\alpha$ by $1$. From (4),
$$
G(\nu+e_\alpha)-G(\nu)
=
\log
\frac{1-m_\alpha^2/(\nu_\alpha+1)^2}
     {1-R^2/(D+1)^2}.
\tag{6}
$$

I claim that at every $\nu$ there is some $\alpha\in I$ for which this difference is negative. Otherwise
$$
\frac{m_\alpha}{\nu_\alpha+1}
\le
\frac{R}{D+1}
\qquad(\alpha\in I).
$$
Hence
$$
D+h
\ge
\sum_{\alpha\in I}(\nu_\alpha+1)
\ge
\frac{M(D+1)}R,
$$
so
$$
R(D+h)\ge M(D+1).
\tag{7}
$$
But
$$
\begin{aligned}
M(D+1)-R(D+h)
&=(M-R)D+M-Rh\\
&\ge 2D+M-3R\\
&\ge 3M-3R\\
&=3(M-R)>0,
\end{aligned}
$$
contradicting (7).

Therefore one can always increase one active coordinate so that $G$ **strictly decreases**.

Starting from any $\nu$, iterate such moves. Then $D\to\infty$. Since, for fixed $m$,
$$
F(n,m)=
\prod_{u=1}^{m}
\frac{n+u}{n-m+u}
\longrightarrow1
\qquad(n\to\infty),
\tag{8}
$$
every active coordinate that tends to infinity contributes $0$ to the limiting logarithmic gap. Any active coordinate that remains bounded contributes a nonnegative quantity, while
$$
\log F(D,R)\to0.
$$
Hence
$$
\lim G(\nu^{(n)})\ge0.
$$

But the constructed sequence $G(\nu^{(n)})$ is strictly decreasing. If its initial value were $\le0$, after one step it would be strictly negative and could never converge to a nonnegative limit. Therefore
$$
G(\nu)>0,
$$
which proves (1).

---

This removes the first caveat completely. In fact, it reveals two useful points.

First, the result is **independent of $p,q,k$**. Those exponents only select a two-dimensional affine slice; positivity of the exponents guarantees that its nonzero tangent directions are mixed-sign directions. The actual theorem concerns the three-cell multinomial coefficient itself.

Second, the trigamma/Cauchy–Schwarz heuristic was pointing in the right direction but is not the clean proof. The exact recurrence (4) contains the small discrete correction that the approximation misses. I would state the result in the paper as a **mixed-direction multinomial log-concavity lemma** and prove it by this descent-to-infinity argument.

For $a=0$ or $b=0$, the corresponding weak inequality follows by continuity (or directly from the support); strictness is the natural statement for $a,b>0$.
