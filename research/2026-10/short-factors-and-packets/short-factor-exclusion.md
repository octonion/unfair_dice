# First-zero exclusion for products of positive linear short factors

> **Theorem.** Let $r\ge2$, $d\ge1$, and $k>rd$ be integers, and let $u_1,\ldots,u_r>0$. Then
> $$
> \boxed{
> A(x)=\prod_{i=1}^{r}(1+u_i x^d)+x^k
> }
> $$
> has no nonzero polynomial cofactor $B$ with nonnegative real coefficients for which $AB$ is a $0$-$1$ polynomial.

In particular, this settles our proposed test family
$$
(1+ux^2)(1+vx^2)+x^k
$$
for **every integer $k>4$**, not just odd $k$.

The proof does not require total positivity or a post-zero continuation theorem. The extra anchors give an elementary coefficient inequality that is already contradictory. This makes precise, for this class, Dvorsky’s suggestion that additional positive terms can make the first-zero equations more restrictive. His discussion of general short parts is explicitly heuristic.

Here is the complete argument.

## 1. A general first-zero coefficient obstruction

We first work with an arbitrary positive short part:
$$
A(x)=1+a_1x^d+a_2x^{2d}+\cdots+a_rx^{rd}+x^k,
\qquad a_j>0,\quad k>rd.
\tag{1}
$$

Suppose that
$$
A(x)B(x)=C(x),
\qquad
B(x)=\sum_n b_nx^n\ge0,
\qquad c_n=[x^n]C\in\{0,1\},
$$
with $B\ne0$.

Removing the lowest power of $x$ from $B$ and $C$, we may assume
$$
b_0=c_0=1.
$$
Throughout, coefficients at negative indices are zero. Since the constant coefficient of $A$ is $1$,
$$
0\le b_n\le c_n\le1.
\tag{2}
$$
Also, $c_d=b_d+a_1$, so
$$
0<a_1\le1.
\tag{3}
$$

The useful obstruction is
$$
\boxed{a_r+a_1a_{r-1}\ge a_1.}
\tag{4}
$$

### Proof of (4)

Take the **first zero of $C$ along the arithmetic progression**
$$
0,d,2d,3d,\ldots.
$$
Thus
$$
N=\min\{jd:j\ge1,\ c_{jd}=0\}.
$$
It exists because $C$ is a polynomial. Since every $a_j$ is positive,
$$
c_{jd}=1\qquad(0\le j\le r),
$$
so $N\ge(r+1)d$.

At $N$, nonnegativity gives
$$
b_N=b_{N-d}=\cdots=b_{N-rd}=b_{N-k}=0.
\tag{5}
$$

Set
$$
X=b_{N-(r+1)d},
\qquad
Y=b_{N-(r+2)d}.
$$
The two preceding product coefficients are $1$. Using the zeros in (5), their equations reduce to
$$
1=a_rX+b_{N-d-k},
\tag{6}
$$
and
$$
1=a_{r-1}X+a_rY+b_{N-2d-k}.
\tag{7}
$$

Now compare with the coefficient at $N-d-k$. Dropping other nonnegative contributions,
$$
\begin{aligned}
1
&\ge c_{N-d-k}\\
&\ge b_{N-d-k}+a_1b_{N-2d-k}\\
&=1+a_1-(a_r+a_1a_{r-1})X-a_1a_rY\\
&=1+a_1-a_1a_{r-1}X-a_r(X+a_1Y).
\end{aligned}
\tag{8}
$$

But
$$
X\le1,
\qquad
X+a_1Y\le1.
\tag{9}
$$
The second inequality follows by inspecting the coefficient at $N-(r+1)d$.

Therefore
$$
1\ge1+a_1-a_1a_{r-1}-a_r,
$$
which proves (4). $\square$

This is the central mechanism:

$$
\boxed{
\text{first zero on one progression}
\;\Longrightarrow\;
\text{consecutive cofactor zeros}
\;\Longrightarrow\;
\text{two exact equations}
\;\Longrightarrow\;
a_r+a_1a_{r-1}\ge a_1.
}
$$

Notice that we never needed all the product coefficients before $N$ to equal $1$. Only those on the chosen progression were required.

## 2. The four-term case: a second inequality gives the contradiction

Specialize to
$$
A(x)=1+\alpha x^d+\beta x^{2d}+x^k,
\qquad \alpha,\beta>0,\quad k>2d.
\tag{10}
$$

The first-zero obstruction says
$$
\boxed{\beta\ge\alpha(1-\alpha).}
\tag{11}
$$

When $0<\alpha<1$, a separate calculation near the leading monomial gives
$$
\boxed{\beta\ge2\alpha^2-\alpha.}
\tag{12}
$$

### Proof of (12)

The first coefficients give
$$
b_d=1-\alpha,
\qquad
b_{2d}=1-\alpha+\alpha^2-\beta.
\tag{13}
$$

At degree $k$, the contribution from $x^k b_0$ is already $1$. Hence
$$
c_k=1,
\qquad
b_k=b_{k-d}=b_{k-2d}=0.
\tag{14}
$$

At degree $k+d$, consequently,
$$
c_{k+d}=b_{k+d}+b_d=b_{k+d}+1-\alpha.
$$
Because $\alpha<1$, this coefficient is positive and therefore equals $1$. Thus
$$
b_{k+d}=\alpha.
\tag{15}
$$

Finally,
$$
\begin{aligned}
1
&\ge c_{k+2d}\\
&=b_{k+2d}+\alpha b_{k+d}+\beta b_k+b_{2d}\\
&=b_{k+2d}+1-\alpha+2\alpha^2-\beta.
\end{aligned}
$$
Nonnegativity of $b_{k+2d}$ proves (12). $\square$

Adding (11) and (12) gives the particularly simple necessary condition
$$
\boxed{2\beta\ge\alpha^2.}
\tag{16}
$$

Now return to our proposed family:
$$
\alpha=u+v,\qquad \beta=uv,\qquad u,v>0.
$$
Condition (16) becomes
$$
2uv\ge(u+v)^2,
$$
or
$$
u^2+v^2\le0,
$$
which is impossible.

Therefore the proposed family is excluded whenever
$$
0<u+v<1.
$$

The case $u+v>1$ was already excluded by $c_d=b_d+u+v\le1$. Only the boundary $u+v=1$ remains.

**A useful strengthening:** the argument above does not require the quadratic short part to have real roots. For any $0<\alpha<1$, it excludes the larger region
$$
\boxed{0<\beta<\frac{\alpha^2}{2}.}
\tag{17}
$$
Our real-rooted short parts satisfy $\beta\le\alpha^2/4$, so they lie strictly inside this excluded region.

## 3. The boundary $u+v=1$ is also excluded

Here
$$
A(x)=1+x^d+\beta x^{2d}+x^k,
\qquad
0<\beta=uv\le\frac14.
\tag{18}
$$

We will obtain a product coefficient at least $9/8$.

From the low-degree coefficients and the saturated coefficient at $k$,
$$
b_d=0,\qquad b_{2d}=1-\beta,
\tag{19}
$$
and
$$
b_k=b_{k-d}=b_{k-2d}=0.
\tag{20}
$$

We need two more low coefficients. Care is necessary here because $k$ may lie between $2d$ and $4d$.

Put
$$
s=3d-k<d.
$$
Since $s<d$, the coefficient $b_s$ is $0$ or $1$: for nonnegative $s<d$, $c_s=b_s$, and negative indices are zero.

At degree $3d$,
$$
c_{3d}=b_{3d}+b_{2d}+\beta b_d+b_s
      =b_{3d}+1-\beta+b_s.
$$
This is positive, so it equals $1$. Therefore
$$
b_{3d}+b_s=\beta<1.
$$
Since $b_s\in\{0,1\}$, we obtain
$$
b_s=0,\qquad b_{3d}=\beta.
\tag{21}
$$

Next put
$$
t=4d-k=s+d<2d.
$$
At this index,
$$
c_t=b_t+b_{t-d}=b_t+b_s=b_t,
$$
so $b_t\in\{0,1\}$. At degree $4d$,
$$
c_{4d}
=b_{4d}+b_{3d}+\beta b_{2d}+b_t
=b_{4d}+\beta+\beta(1-\beta)+b_t.
$$
The strictly positive terms apart from $b_t$ force $b_t=0$, and then $c_{4d}=1$. Hence
$$
b_{4d}=(1-\beta)^2.
\tag{22}
$$

Now examine the coefficients after $k$. Equation (20) gives
$$
c_{k+d}=b_{k+d},
$$
so $b_{k+d}\in\{0,1\}$. But
$$
c_{k+2d}=b_{k+2d}+b_{k+d}+1-\beta\le1,
$$
which forces
$$
b_{k+d}=0,\qquad b_{k+2d}=\beta.
\tag{23}
$$

Then
$$
c_{k+3d}=b_{k+3d}+b_{k+2d}+\beta b_{k+d}+b_{3d}
        =b_{k+3d}+2\beta.
$$
It is positive and therefore equals $1$, giving
$$
b_{k+3d}=1-2\beta.
\tag{24}
$$

Finally,
$$
\begin{aligned}
c_{k+4d}
&=b_{k+4d}+b_{k+3d}+\beta b_{k+2d}+b_{4d}\\
&\ge(1-2\beta)+\beta^2+(1-\beta)^2\\
&=2(1-\beta)^2\\
&\ge 2\left(\frac34\right)^2
=\frac98>1.
\end{aligned}
$$
This contradiction closes the boundary case.

Thus we have proved, for arbitrary $d\ge1$ and $k>2d$,
$$
\boxed{
(1+ux^d)(1+vx^d)+x^k
\text{ has no nonzero nonnegative $0$-$1$ cofactor.}
}
\tag{25}
$$

## 4. Three or more linear factors are easier

Now let
$$
G(y)=\prod_{i=1}^{r}(1+u_i y)
    =1+a_1y+\cdots+a_ry^r,
\qquad r\ge3.
$$
Write
$$
S=u_1+\cdots+u_r=a_1.
$$
An assumed factorization forces $0<S\le1$.

The coefficients are elementary symmetric functions of the $u_i$. Expanding $S^j$ and retaining only products involving distinct indices gives
$$
j!a_j\le S^j,
\qquad\text{so}\qquad
a_j\le\frac{S^j}{j!}.
\tag{26}
$$

Consequently,
$$
\begin{aligned}
a_r+a_1a_{r-1}
&\le \frac{S^r}{r!}
   +S\frac{S^{r-1}}{(r-1)!}\\
&=\frac{r+1}{r!}S^r\\
&\le\frac23S\\
&<S=a_1.
\end{aligned}
\tag{27}
$$
Here we used $r\ge3$ and $S\le1$.

But this contradicts the first-zero obstruction (4).

Together with the two-factor argument, this proves the theorem for every $r\ge2$. $\square$
