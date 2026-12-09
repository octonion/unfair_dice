# Norm, reciprocal factors and exceptional parameters

## 1. Uniform arithmetic obstruction

Suppose
$$
(1+ax^b+x^k)Q(x)=C(x),
\qquad
0<b<k,\quad 0<a<1,
$$
where $Q\ne0$ has nonnegative coefficients and $C$ has coefficients in $\{0,1\}$.

Then necessarily:

$$
\boxed{
a\text{ is an algebraic integer},\qquad
0<a<\frac12,\qquad
[\mathbf Q(a):\mathbf Q]\ge5.
}
\tag{1}
$$

Moreover, $\mathbf Q(a)$ cannot be totally real.

Write the monic minimal polynomial as
$$
m(t)=t^d-s_1t^{d-1}+s_2t^{d-2}-s_3t^{d-3}+\cdots+(-1)^ds_d.
\tag{2}
$$
The first coefficients must satisfy
$$
\boxed{s_1,s_2\in\{0,1\}}
\tag{3}
$$
and
$$
\begin{array}{c|c}
(s_1,s_2)&\text{possible }s_3\\ \hline
(0,0)&0,1\\
(1,0)&-1,0\\
(0,1)&-1,0,1\\
(1,1)&0,1,2.
\end{array}
\tag{4}
$$

If $d=5$, the minimal polynomial must be one of
$$
\boxed{
\begin{aligned}
m_1(t)&=t^5+t^3+2t-1,\\
m_2(t)&=t^5+t^3+t^2+2t-1,\\
m_3(t)&=t^5+t^3+t^2+3t-1.
\end{aligned}}
\tag{5}
$$

These restrictions are uniform in both exponents. Oddness is not needed.

## 2. Normalization and the strict bound $a<\tfrac12$

Remove the lowest power of $x$ from $Q$. Then
$$
q_0=1,\qquad 0\le q_n\le1.
$$

Reverse the factorization when necessary, and put
$$
h=\min(b,k-b).
$$
We may work with
$$
F_a(x)=1+ax^h+x^k,\qquad 2h<k.
\tag{6}
$$
The case $k=2h$ is immediately impossible: $q_h=1-a>0$, and the product coefficient at $2h$ exceeds $1$.

Coefficient comparison gives
$$
c_n=q_n+a q_{n-h}+q_{n-k}\in\{0,1\}.
\tag{7}
$$
All sequences are extended by zero at negative indices and beyond their polynomial degrees.

Because $2h<k$,
$$
q_h=1-a,\qquad q_{2h}=1-a+a^2.
$$
At degree $k$, the contribution $q_0=1$ forces
$$
q_k=q_{k-h}=0.
$$
Consequently,
$$
q_{k+h}=a,\qquad q_{k+2h}=a(1-2a),
$$
so $a\le\tfrac12$.

As before, $a$ is an algebraic integer: every root of the monic factor $F_a$ is a root of the monic integer polynomial $C$, and $a$ is an elementary symmetric function of those roots. Thus $a=\tfrac12$ is impossible, proving
$$
0<a<\frac12.
\tag{8}
$$

## 3. The integer-factor reversal lemma

For a polynomial $P$, write
$$
P^*(x)=x^{\deg P}P(x^{-1}).
$$

### Lemma

Suppose
$$
C(x)=A(x)B(x)\in\{0,1\}[x],
$$
where $A,B\in\mathbf Z[x]$ are monic and have constant coefficient $1$. Then
$$
\boxed{A^*(x)B(x)\in\{0,1\}[x].}
\tag{9}
$$

Neither $A$ nor $B$ is assumed nonnegative.

**Proof.** Put $R=A^*B=\sum r_nx^n$. Then
$$
RR^*=CC^*,
\qquad R(1)=C(1).
$$
Taking the central coefficient of the first identity,
$$
\sum_n r_n^2=\sum_n c_n^2=C(1).
$$
The second identity gives $\sum_n r_n=C(1)$. Therefore
$$
\sum_n r_n(r_n-1)=0.
$$
Every summand is nonnegative because $r_n\in\mathbf Z$. Hence every $r_n$ is $0$ or $1$. $\square$

### Apply this to the Galois norm

Let $a_1=a,\ldots,a_d$ be the conjugates of $a$, and put
$$
U=1+x^k.
$$
The norm polynomial is
$$
N(x)=\prod_{i=1}^d(U+a_ix^h)
=\sum_{j=0}^d s_jx^{jh}U^{d-j},
\qquad s_0=1.
\tag{10}
$$

Every conjugate factor divides $C$. Distinct conjugate factors are coprime: a common root would satisfy
$$
(a_i-a_j)x^h=0,
$$
which is impossible. Thus
$$
C=NH,\qquad H\in\mathbf Z[x],\qquad H(0)=1.
\tag{11}
$$

By the lemma,
$$
\boxed{\widehat C:=N^*H\in\{0,1\}[x].}
\tag{12}
$$
Explicitly,
$$
N^*(x)=\sum_{j=0}^d s_jx^{j(k-h)}U^{d-j}.
\tag{13}
$$

We now have two binary products, $NH$ and $N^*H$, involving the same integer polynomial $H$. That supplies the new restrictions.

## 4. The forced zeros needed for coefficient comparison

We need only a few early coefficients, not an all-one continuation.

First,
$$
\boxed{
q_{3h-k}=q_{4h-k}=0,
\qquad
c_{3h-k}=c_{4h-k}=0.
}
\tag{14}
$$

To prove the first assertion, note that $3h-k<h$. If the index is nonnegative, then
$$
q_{3h-k}=c_{3h-k}\in\{0,1\}.
$$
If it were $1$, the coefficient at $3h$ would satisfy
$$
c_{3h}\ge q_{3h-k}+a q_{2h}>1.
$$
Hence it is zero. It follows that
$$
q_{3h}=1-aq_{2h}=1-a+a^2-a^3>0.
$$

Next, $4h-k<2h<k$, and its predecessor under subtraction of $h$ is the zero just proved. Therefore
$$
q_{4h-k}=c_{4h-k}\in\{0,1\}.
$$
A value $1$ would give
$$
c_{4h}\ge1+a q_{3h}>1.
$$
Thus this coefficient is zero as well, and
$$
q_{4h}=1-a+a^2-a^3+a^4>0.
$$

In particular,
$$
\boxed{c_h=c_{2h}=c_{3h}=c_{4h}=1.}
\tag{15}
$$

Write $H_n=[x^n]H$. Since $N$ has no nonconstant term below degree $h$,
$$
H_{3h-k}=0.
$$
At $4h-k$, the only additional possible term is $s_1H_{3h-k}$, so
$$
\boxed{H_{3h-k}=H_{4h-k}=0.}
\tag{16}
$$

## 5. The first three elementary symmetric sums

### The first coefficient

Because $k-h>h$, coefficient comparison at $h$ gives
$$
1=c_h=H_h+s_1,
\qquad
\widehat c_h=H_h\in\{0,1\}.
$$
Therefore
$$
s_1\in\{0,1\},\qquad H_h=1-s_1.
\tag{17}
$$

### The second coefficient

At $2h$,
$$
1=c_{2h}=H_{2h}+s_1H_h+s_2.
$$
But $s_1H_h=s_1(1-s_1)=0$. Also
$$
\widehat c_{2h}
=H_{2h}+s_1H_{3h-k}
=H_{2h}.
$$
Hence
$$
s_2\in\{0,1\},\qquad H_{2h}=1-s_2.
\tag{18}
$$

### The third coefficient

Set
$$
B=1-s_1-s_2+2s_1s_2.
$$
Since $s_1,s_2$ are bits, $B$ is $1$ when they agree and $0$ otherwise.

At $3h$, the possible contribution from $U^d$ is $dH_{3h-k}=0$, so
$$
1=H_{3h}+s_1H_{2h}+s_2H_h+s_3.
$$
Thus
$$
H_{3h}=B-s_3.
\tag{19}
$$

For the reversed norm,
$$
\widehat c_{3h}
=H_{3h}+s_1H_{4h-k}+s_2H_{5h-2k}
=H_{3h}+s_2H_{5h-2k}.
$$
The index $5h-2k$ is less than $h$, so
$$
\varepsilon:=H_{5h-2k}=c_{5h-2k}\in\{0,1\}.
$$
Writing $v=\widehat c_{3h}\in\{0,1\}$, we obtain
$$
\boxed{s_3=B+s_2\varepsilon-v.}
\tag{20}
$$
This gives exactly table (4).

These calculations remain valid when one of the displayed indices is negative, under the zero-extension convention.

## 6. Complete exclusion in algebraic degrees at most four

The constant coefficient $s_d$ of the minimal polynomial, up to sign, is a **nonzero integer**.

For $d=2$, the equation $m(a)=0$ gives
$$
s_2=s_1a-a^2.
$$
Since $s_1\in\{0,1\}$ and $0<a<\tfrac12$, the right side lies strictly between $-1$ and $1$, which is impossible for nonzero integral $s_2$.

For $d=3$,
$$
s_3=a^3-s_1a^2+s_2a.
$$
Again,
$$
-1<a^3-s_1a^2+s_2a<1,
$$
contradicting nonzero integral $s_3$.

For $d=4$,
$$
s_4=-a^4+s_1a^3-s_2a^2+s_3a.
\tag{21}
$$
Use table (4):

$$
\begin{array}{c|c|c}
(s_1,s_2)&s_3&s_4\\ \hline
(0,0)&0,1&-a^4+s_3a\\
(1,0)&-1,0&a^3-a^4+s_3a\\
(0,1)&-1,0,1&-a^4-a^2+s_3a\\
(1,1)&0,1,2&-a^4+a^3-a^2+s_3a.
\end{array}
$$

Each expression is strictly between $-1$ and $1$. The potentially largest value in the last row satisfies
$$
-a^4+a^3-a^2+2a
=
2a-a^2(1-a+a^2)<2a<1.
$$
The potentially smallest value in the third row satisfies
$$
-a^4-a^2-a>
-\left(\frac1{16}+\frac14+\frac12\right)>-1.
$$
The other bounds are immediate.

Thus $s_4$ cannot be a nonzero integer. Degree one is already excluded by integrality of $a$.

This proves
$$
\boxed{[\mathbf Q(a):\mathbf Q]\ge5}
$$
for every possible factorization, uniformly in the exponents.

## 7. One more coefficient reduces degree five to three quintics

The same calculation can be continued one step without introducing a $k$-dependent case analysis.

Define the binary quantities
$$
\begin{aligned}
\varepsilon&=c_{5h-2k},&
v&=\widehat c_{3h},\\
\varphi&=c_{6h-2k},&
\gamma&=c_{7h-3k},&
w&=\widehat c_{4h}.
\end{aligned}
\tag{22}
$$
They satisfy
$$
\boxed{\varepsilon\le\varphi,\qquad \varphi\gamma=0.}
\tag{23}
$$

Indeed,
$$
q_{6h-2k}=\varphi-a\varepsilon\ge0
$$
gives the first inequality. If $\gamma=1$, then $q_{7h-3k}=1$, and the unit-coefficient collision forces
$$
q_{6h-2k}=0.
$$
Hence $\varphi=a\varepsilon$, which, since $\varphi,\varepsilon$ are bits and $0<a<1$, requires both to be zero.

Coefficient comparison at $4h$ gives
$$
\boxed{
s_4=
1-s_1B+(2s_1-1)s_3
+s_2\varphi-s_1s_2\varepsilon+s_3\gamma-w,
}
\tag{24}
$$
together with
$$
s_3=B+s_2\varepsilon-v.
$$

For clarity, the cancellation behind (24) is as follows. The recurrence and $q_{4h}>0$ imply
$$
q_{5h-k}=0,\qquad c_{5h-k}=\varepsilon.
$$
Consequently,
$$
H_{5h-k}=-(d-1)\varepsilon,
\qquad
H_{6h-2k}=\varphi-s_1\varepsilon,
\qquad
H_{7h-3k}=\gamma.
$$
In $\widehat c_{4h}$, the term
$$
s_1H_{5h-k}
$$
cancels the cross term
$$
(d-1)s_1\varepsilon
$$
from $x^{k-h}U^{d-1}$. Substituting the remaining terms into $c_{4h}=1$ yields (24).

Now suppose $d=5$. Then
$$
s_5=a^5-s_1a^4+s_2a^3-s_3a^2+s_4a
\tag{25}
$$
must be a nonzero integer.

Substituting the binary possibilities in (20), (23), and (24), one obtains
$$
-1<s_5<2.
$$
All possibilities also satisfy $s_5<1$, except
$$
(s_1,s_2,s_3,s_4)
=
(0,1,0,2),\quad
(0,1,-1,2),\quad
(0,1,-1,3).
\tag{26}
$$
Thus $s_5=1$, and these are precisely the three polynomials in (5).

This last reduction is a fixed Boolean calculation, independent of $b$ and $k$. I checked it with exact rational Bernstein coefficients on $0\le a\le\tfrac12$. The accompanying certificate also checks every degree-three and degree-four inequality:

[Exact coefficient-and-sign certificate](norm_flip_trace_certificate.py) · [Certificate output](norm_flip_trace_certificate.json)

The certificate verifies these finite identities and bounds; it does **not** claim to eliminate the three quintics.

## 8. Totally real parameters are excluded in every degree

There is a separate global exclusion that should be included in the arithmetic filter.

Suppose $K=\mathbf Q(a)$ is totally real. Let $D=\deg C$ and put
$$
R=F_aQ^*=\sum_{n=0}^D r_nx^n.
$$
Its coefficients are algebraic integers in $K$, and
$$
RR^*=CC^*,\qquad R(1)=C(1).
$$
Therefore
$$
\sum_n r_n^2=\sum_n r_n=C(1).
$$

Set
$$
\beta_n=2r_n-1.
$$
Then
$$
\sum_{n=0}^D\beta_n^2=D+1.
\tag{27}
$$
Each $\beta_n$ is a nonzero algebraic integer: a zero would imply that the algebraic integer $r_n$ equals $\tfrac12$.

For every $n$, total reality and the arithmetic–geometric mean inequality give
$$
\frac1d\sum_{\sigma:K\hookrightarrow\mathbf R}\sigma(\beta_n)^2
\ge
\left|N_{K/\mathbf Q}(\beta_n)\right|^{2/d}
\ge1.
$$
Taking the trace of (27), equality must hold for every $n$. Hence $\beta_n=\pm1$, and every $r_n$ is $0$ or $1$.

But at $n=\deg Q$,
$$
r_n=q_0+a q_h+q_k
=1+a(1-a)>1,
$$
a contradiction.

Thus
$$
\boxed{\mathbf Q(a)\text{ cannot be totally real}.}
\tag{28}
$$

## 9. Why this still does not eliminate every exceptional configuration

The obstruction is now sharper, but it is still present.

Consider
$$
m_1(t)=t^5+t^3+2t-1.
$$
It is irreducible over $\mathbf Q$: its reduction
$$
t^5+t^3+1
$$
is irreducible over $\mathbf F_2$. It has a unique real root
$$
a\approx0.4465852612,
$$
because
$$
m_1'(t)=5t^4+3t^2+2>0
$$
for every real $t$.

This parameter passes the arithmetic restrictions established above:

$$
0<a<\frac12,\qquad
a\text{ is an algebraic integer},\qquad
N_{\mathbf Q(a)/\mathbf Q}(a)=1,
$$
its field is not totally real, and
$$
(s_1,s_2,s_3)=(0,1,0)
$$
is allowed by (3)–(4).

**This is not a counterexample to the trinomial theorem, and I have not shown that it occurs in a feasible anchor gcd.** It demonstrates that the proved arithmetic restrictions still leave genuine algebraic parameters to exclude.

In particular, at a first nonstructural zero, we still need to rule out
$$
m_i(t)\mid
\gcd\bigl(p_{N-h}(t),p_{N-k}(t)\bigr)
$$
at the relevant real root for each of the three quintics—or prove that every such occurrence has an impossible continuation. Higher-degree minimal polynomials require an additional argument as well.

The exact global system available for that task is
$$
\begin{aligned}
C_n&=
\sum_{j=0}^d s_j
\sum_{\ell=0}^{d-j}
\binom{d-j}{\ell}
H_{n-jh-\ell k}
\in\{0,1\},\\
\widehat C_n&=
\sum_{j=0}^d s_j
\sum_{\ell=0}^{d-j}
\binom{d-j}{\ell}
H_{n-j(k-h)-\ell k}
\in\{0,1\},
\end{aligned}
\tag{29}
$$
with
$$
H\in\mathbf Z[x],
\qquad
Q=\frac{N}{F_a}H\ge0.
\tag{30}
$$
The low-degree argument uses only the beginning of this coupled system. I have not proved that the full system is inconsistent for every remaining $m$.
