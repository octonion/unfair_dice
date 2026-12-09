# Residue-cycle identities and the spacing-three branch

Let
$$
c_n=q_n+a q_{n-b}+q_{n-k}\in\{0,1\},
\qquad (b,k)=1,
$$
and let $E_hq_n=q_{n-h}$. Put
$$
A=I+aE_b,\qquad K=E_k.
$$
On any interval where the product digits are all $1$,
$$
(A+K)q=\mathbf 1.
$$

Because $A$ and $K$ commute,
$$
(A+K)\bigl(A^{b-1}-A^{b-2}K+\cdots+(-1)^{b-1}K^{b-1}\bigr)
=A^b-(-K)^b.
$$
Hence we get the exact scalar residue-cycle recurrence
$$
\boxed{
\bigl((I+aE_b)^b-(-1)^bE_{bk}\bigr)q_n=\rho_b(a),
}
\tag{1}
$$
where
$$
\rho_b(a)
=\sum_{j=0}^{b-1}(-1)^j(1+a)^{b-1-j}
=\frac{(1+a)^b-(-1)^b}{2+a}.
\tag{2}
$$

This is, I think, the right rigorous explanation of the parity effect.

For odd $b$,
$$
\boxed{
q_n+\sum_{j=1}^b\binom bj a^j q_{n-jb}+q_{n-bk}
=\rho_b(a).
}
\tag{3}
$$
Every term on the left has a positive sign.

For even $b$,
$$
\boxed{
q_n+\sum_{j=1}^b\binom bj a^j q_{n-jb}-q_{n-bk}
=\rho_b(a).
}
\tag{4}
$$
The far term has the opposite sign. This is exactly the exceptional mechanism seen computationally.

There is an equivalent polynomial-norm identity. If $\zeta$ runs over the $b$th roots of unity, coprimality gives
$$
\prod_{\zeta^b=1}
\left(1+ax^b+\zeta^k x^k\right)
=
(1+ax^b)^b-(-x^k)^b.
$$
Writing $y=x^b$, this is
$$
\boxed{(1+ay)^b+y^k}\qquad(b\ {\rm odd}),
\tag{5}
$$
but
$$
\boxed{(1+ay)^b-y^k}\qquad(b\ {\rm even}).
\tag{6}
$$
So the parity distinction is not merely first-order: it is built into the exact residue-class norm.

### First-zero identity

Suppose $N$ is the first zero after an all-one stretch. Then
$$
q_N=q_{N-b}=q_{N-k}=0.
$$
In (1), the right side loses exactly $1$, because $c_N$ changes from the hypothetical value $1$ to $0$. Consequently, for odd $b$,
$$
\boxed{
\sum_{j=2}^b\binom bj a^j q_{N-jb}
+q_{N-bk}
=\rho_b(a)-1.
}
\tag{7}
$$

This rigorously recovers the small-$a$ phenomenon:
$$
\rho_b(a)-1=\frac{b-1}{2}a+O(a^2),
$$
so
$$
q_{N-bk}=\frac{b-1}{2}a+O(a^2)
\qquad(b\ {\rm odd}).
\tag{8}
$$
For even $b$, by contrast, $\rho_b(0)=0$, and the corresponding identity gives
$$
q_{N-bk}=1+O(a).
\tag{9}
$$
Thus the odd case forces a **low** coefficient one complete residue cycle backward, while the even case forces a **high** coefficient. That is precisely the difference your support argument was detecting.

For $b=3$, equations (3) and (7) become especially simple:
$$
\boxed{
q_n+3a q_{n-3}+3a^2q_{n-6}+a^3q_{n-9}+q_{n-3k}
=1+a+a^2,
}
\tag{10}
$$
and at the first zero,
$$
\boxed{
3a^2q_{N-6}+a^3q_{N-9}+q_{N-3k}
=a+a^2.
}
\tag{11}
$$

That is already a substantial replacement for the heuristic $S+b\subseteq S$.

## The $b=3$ branch is essentially forced

Now assume $3\nmid k$, and put
$$
r\equiv k\pmod3,\qquad s\equiv-k\pmod3.
$$

For $n<k$, each residue class evolves independently:
$$
c_n=q_n+a q_{n-3}.
$$
Once a residue class becomes positive, it stays positive, because
$$
q_n=1-aq_{n-3}>0.
$$

At degree $k$,
$$
c_k=q_k+a q_{k-3}+q_0\le1
$$
and $q_0=1$. Hence
$$
q_k=q_{k-3}=0.
\tag{12}
$$
Therefore the residue class $r$ cannot have activated below $k$.

Suppose the remaining nonzero class $s$ first activates at $t<k$. Then $q_t=1$. Along the residue-$0$ chain leading to $k+t-3$, every $k$-source is an earlier point of the still-inactive $s$-class, so
$$
q_{k+t-3}>0.
$$
But then
$$
c_{k+t}\ge q_t+a q_{k+t-3}>1,
$$
a contradiction.

Therefore every actual factorization must satisfy
$$
\boxed{
q_n=0\quad(0<n<k,\;3\nmid n),
}
\tag{13}
$$
while
$$
q_{3j}=1-a+a^2-\cdots+(-a)^j>0.
\tag{14}
$$

The next two forced coefficients are
$$
q_{k+3}=a,\qquad
q_{k+6}=a(1-2a).
$$
Thus survival forces
$$
\boxed{a\le\frac12.}
\tag{15}
$$

The same activation-collision argument works in the interval $k\le n\le2k$. The residue class $s=-k\pmod3$ must remain identically zero there; activating it at $t$ produces the contradiction at $t+k$. For $0<a<1/2$, the other two classes are strictly positive. In particular, the product pattern through $2k$ is unique.

This already eliminates the enormous continuation tree before $2k$.

## Exact three-residue generating function

The unique hypothetical continuation in which every product digit after $2k$ is $1$ has a remarkably simple form.

Take first $k=3m+1$, set $y=x^3$,
$$
A=1+ay,\qquad G=\frac1{1-y}.
$$
Writing
$$
Q(x)=Q_0(y)+xQ_1(y)+x^2Q_2(y),
$$
the forced product has
$$
C_0=G,\qquad
C_1=y^mG,\qquad
C_2=y^{2m+1}G.
$$
Solving the three cyclic equations gives
$$
\boxed{
Q_0
=
G\,\frac{A^2+y^k-Ay^{k+1}}{A^3+y^k},
}
\tag{16}
$$
$$
\boxed{
Q_1
=
G\,y^m
\frac{A^2-A+y^{k+1}}{A^3+y^k},
}
\tag{17}
$$
$$
\boxed{
Q_2
=
G\,y^{2m}
\frac{A^2y-A+1}{A^3+y^k}.
}
\tag{18}
$$
For $k=3m+2$, $Q_0$ is unchanged and $Q_1,Q_2$ interchange cyclically, with the corresponding one-power shift. Thus both congruence classes are governed by the same scalar denominator
$$
\boxed{(1+ay)^3+y^k.}
\tag{19}
$$

Notice
$$
A^2-A=ayA,
$$
and
$$
A^2y-A+1
=y\bigl((1-a)+2ay+a^2y^2\bigr),
\tag{20}
$$
whose displayed coefficients are positive for $0<a<1$. This explains why the $b=3$ case is so much more rigid than the $b=2$ orientation.

## The four numerical-looking constraints collapse to two

Extracting coefficients from (16)–(18) gives, uniformly for both $k\bmod3$, the following two asymptotic-exact formulas. Put
$$
C(a)=a^3+2a^2+a-1
$$
and
$$
H(a)=
56a^6+127a^5+61a^4-24a^3-7a^2+3a-3.
$$
For $k\ge13$,
$$
q^*_{5k+3}
=
\frac{a\,C(a)}{(1+a)^3}+E_k(a),
\tag{21}
$$
where
$$
|E_k(a)|
\le
\frac{a^{k+1}(k+3)^2}{(1+a)^3},
\tag{22}
$$
and
$$
q^*_{5k+12}
=
-\frac{a\,H(a)}{(1+a)^3}+F_k(a),
\tag{23}
$$
where
$$
|F_k(a)|
\le
\frac{a^{k+4}(k+6)^2}{(1+a)^3}.
\tag{24}
$$

These are not heuristic asymptotics: they come by expanding
$$
\frac1{A^3+y^k}
=A^{-3}-y^kA^{-6}+\cdots
$$
and, at these degrees, only the displayed finite number of translates can contribute. The errors above are the exact final truncated tails bounded crudely.

Now split at
$$
a_0=\frac{23}{50}=0.46.
$$

If $0<a\le0.46$, then $C$ is increasing and
$$
C(0.46)=-0.019464.
$$
Moreover
$$
a^k(k+3)^2
\le 0.46^{13}\,16^2
<0.01058.
$$
Therefore
$$
\boxed{q^*_{5k+3}<0.}
\tag{25}
$$

If $0.46\le a\le1/2$, then $H$ is increasing on this interval and
$$
H(0.46)=0.440274581376\ldots,
$$
whereas
$$
a^{k+3}(k+6)^2
\le2^{-16}19^2
<0.00551.
$$
Hence
$$
\boxed{q^*_{5k+12}<0.}
\tag{26}
$$

So we have proved the following strong intermediate result:

$$
\boxed{
\begin{minipage}{0.86\linewidth}
For every $k\ge13$ with $3\nmid k$, and every $0<a\le1/2$, the unique all-one continuation forced by the pre-$2k$ pattern acquires a negative coefficient no later than $5k+12$.
\end{minipage}}
\tag{27}
$$

This is cleaner than the original $3k+12,4k+15,5k+3,5k+12$ squeeze: the last two coefficients alone suffice once $a\le1/2$.

### What remains

There is now only one genuinely substantive gap before the complete uniform $b=3$ theorem: rule out a **zero product digit between $2k$ and the negative coefficient in (27)**. If $N$ were the first such zero, we need
$$
q^*_{N-3}=q^*_{N-k}=0.
\tag{28}
$$

The explicit formulas (16)–(18) turn this into a finite algebraic lemma, not an asymptotic problem. In fact the symbolic pattern is considerably stronger than expected: for $k\ge13$, throughout
$$
3k\le N\le5k+12,
$$
the common divisor appears to satisfy
$$
\boxed{
\gcd_{\mathbf Z[a]}
\bigl(q^*_{N-3},q^*_{N-k}\bigr)
\mid
a(a-1)\bigl(1-a+a^2-\cdots+(-a)^{k-1}\bigr).
}
\tag{29}
$$
The right side has no zero in $0<a<1$. For $2k<N<3k$, the residue-lane inequalities above already rule out (28).

I have not yet promoted (29) from the coefficient formulas to a uniform Bézout identity, so I would **not yet call the $b=3$ theorem proved**. But the problem has now been reduced very sharply: prove (29) directly from (16)–(18). Once that is done, (27) immediately closes every $k\ge13$, leaving only the finite cases $k<13$.
