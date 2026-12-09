# A uniform small-parameter obstruction for odd spacing

## 1. A uniform theorem for every odd $b$

First assume
$$
1<b<k,\qquad b\ \text{odd},\qquad (b,k)=1.
$$

Define
$$
D=6(b+1)k,\qquad
I=\left\lfloor\frac{D}{b}\right\rfloor,\qquad
J=\frac{D}{k}=6(b+1),
$$
and
$$
H=\binom{I+J+1}{J},\qquad
\varepsilon_{b,k}=\frac{1}{2(H+1)}.
$$

**Theorem.** For
$$
0<a\le \varepsilon_{b,k},
$$
there do not exist nonnegative numbers $q_0,\ldots,q_D$, with $q_0=1$, such that
$$
q_n+a q_{n-b}+q_{n-k}\in\{0,1\}
\qquad(0\le n\le D),
\tag{1}
$$
where coefficients with negative indices are zero.

In particular,
$$
(1+ax^b+x^k)Q(x)\in\{0,1\}[x],\qquad Q\ge0
$$
implies $Q=0$ throughout this parameter range.

This is stronger than excluding polynomial cofactors: **even a feasible initial coefficient string of length $D+1$ is impossible.**

The numerical bound on $\varepsilon_{b,k}$ is conservative. For fixed $b$,
$$
\varepsilon_{b,k}\asymp_b k^{-6(b+1)}.
$$
The main point is the uniform mechanism and the finite depth $D=O(bk)$.

Here is a complete proof.

## 2. Symbolic coefficient polynomials cannot vanish identically after a bounded degree

Suppose a putative coefficient string exists. Write
$$
c_n=q_n+a q_{n-b}+q_{n-k}\in\{0,1\}.
$$
As in the $b=3$ note, nonnegativity gives $0\le q_n\le1$, and a zero product digit forces all three contributing coefficients to vanish.

Freeze the digits $c_n$, and introduce an indeterminate $t$. Define
$$
p_n(t)=c_n-tp_{n-b}(t)-p_{n-k}(t),
\qquad p_n=0\quad(n<0).
\tag{2}
$$
Then
$$
p_n\in\mathbf Z[t],\qquad p_n(a)=q_n.
$$

The following lemma is the main structural observation.

### Lemma 1: uniform nonvanishing

Let
$$
M=(b-1)(k+b).
$$
For every choice of digits $c_n\in\{0,1\}$ with $c_0=1$,
$$
\boxed{n\ge M\quad\Longrightarrow\quad p_n(t)\not\equiv0.}
\tag{3}
$$

This lemma does not require $b$ to be odd.

**Proof.** The formal expansion
$$
\frac1{1+tx^b+x^k}
=
\sum_{i,\ell\ge0}
(-1)^{i+\ell}\binom{i+\ell}{\ell}
t^i x^{bi+k\ell}
$$
gives
$$
[t^i]p_n(t)
=
(-1)^i
\sum_{\substack{\ell\ge0\\bi+k\ell\le n}}
(-1)^\ell\binom{i+\ell}{\ell}
c_{n-bi-k\ell}.
\tag{4}
$$

Since $(b,k)=1$, choose the unique $j\in\{0,\ldots,b-1\}$ for which
$$
jk\equiv n\pmod b.
$$
Put
$$
i=\frac{n-jk}{b}.
$$
For $n\ge M$, we have
$$
i\ge b-1\ge j.
$$

Equation (4) becomes
$$
[t^i]p_n(t)
=
(-1)^i
\sum_{\ell=0}^{j}
(-1)^\ell
\binom{i+\ell}{\ell}
c_{(j-\ell)k}.
\tag{5}
$$

The last term has magnitude
$$
\binom{i+j}{j},
$$
because its digit is $c_0=1$.

Set $B_\ell=\binom{i+\ell}{\ell}$. For $1\le\ell\le j$,
$$
\frac{B_\ell}{B_{\ell-1}}
=
\frac{i+\ell}{\ell}\ge2,
$$
since $i\ge j\ge\ell$. Consequently,
$$
\sum_{\ell=0}^{j-1}B_\ell<B_j.
$$
Thus the last term in (5) strictly dominates the sum of the magnitudes of every other possible term. It cannot cancel. Hence $p_n\not\equiv0$. $\square$

### What this says about branching

An identically zero cofactor coefficient is the source of a genuinely free symbolic choice. Lemma 1 shows that such zeros cannot occur after degree $M$.

In particular, **an infinite symbolic branch that remains feasible on a sufficiently small right-neighborhood of $a=0$ must have**
$$
c_n=1\qquad(n\ge M).
\tag{6}
$$

Indeed, $c_n=0$ would force $p_n=0$ on that neighborhood and therefore $p_n\equiv0$, contradicting the lemma.

This supplies the eventual all-one structure missing from our original parity-tail argument. The next step makes “sufficiently small” explicit and works with only finitely many coefficients.

## 3. A single parameter bound controls every possible digit string

We need to transfer feasibility at a small positive value $a$ to signs at $t=0^+$, uniformly over all possible digits.

For $n\le D$, equation (4) gives
$$
\bigl|[t^i]p_n(t)\bigr|
\le
\sum_{\ell=0}^{J}\binom{i+\ell}{\ell}
=
\binom{i+J+1}{J}
\le H.
\tag{7}
$$
Also $\deg p_n\le I$. Therefore the coefficient heights of $p_n$ and $1-p_n$ are at most $H+1$.

### Lemma 2: uniform sign stability near zero

Let $P\in\mathbf Z[t]$ be nonzero, with all coefficients of magnitude at most $H+1$. If
$$
0<t\le\frac1{2(H+1)},
$$
then $P(t)$ has the sign of its lowest-degree nonzero coefficient. In particular, it cannot vanish there.

**Proof.** Write
$$
P(t)=t^m\bigl(u_m+u_{m+1}t+\cdots\bigr),
\qquad u_m\ne0.
$$
Since $u_m$ is an integer, $|u_m|\ge1$. Meanwhile,
$$
\left|\sum_{r\ge1}u_{m+r}t^r\right|
\le
(H+1)\frac{t}{1-t}
\le
\frac{H+1}{2H+1}<1.
$$
The remaining terms cannot change the sign of $u_m$. $\square$

Now suppose $0<a\le\varepsilon_{b,k}$ and the putative string satisfies (1). Because
$$
0\le p_n(a)\le1,
$$
Lemma 2 implies that both $p_n(t)$ and $1-p_n(t)$ are nonnegative for sufficiently small positive $t$.

Define
$$
r_n=p_n(0),\qquad d_n=p_n'(0).
$$
Then
$$
r_n\in\{0,1\},
\tag{8}
$$
because $r_n$ is an integer in $[0,1]$. Moreover,
$$
r_n=0\Longrightarrow d_n\ge0,
\qquad
r_n=1\Longrightarrow d_n\le0.
\tag{9}
$$

There is a second consequence. If $c_n=0$, then $q_n=p_n(a)=0$. Lemma 2 forces
$$
p_n\equiv0.
$$
Combining this with Lemma 1 gives the actual finite statement
$$
\boxed{c_n=1\qquad(M\le n\le D).}
\tag{10}
$$

No compactness argument or unproved stabilization statement is being used.

## 4. The all-one stretch forces a periodic binary tail

Evaluating (2) at zero and differentiating there gives
$$
r_n+r_{n-k}=c_n,
\tag{11}
$$
and
$$
d_n+d_{n-k}=-r_{n-b}.
\tag{12}
$$

On the stretch (10),
$$
r_n+r_{n-k}=1.
$$
Thus, whenever the indices remain in the available range,
$$
r_{n+k}=1-r_n,\qquad
r_{n+2k}=r_n.
\tag{13}
$$

We have now proved exactly the complementary periodic structure that previously appeared only as a hypothesis.

Take
$$
T=M+b.
$$
The values
$$
r_T,r_{T+1},\ldots,r_{T+2k-1}
$$
define a binary function on $\mathbf Z/2k\mathbf Z$. Its support $S$ satisfies
$$
S\sqcup(S+k)=\mathbf Z/2k\mathbf Z,
\qquad |S|=k.
\tag{14}
$$

Since $b$ is odd and $(b,k)=1$,
$$
(b,2k)=1.
$$
Translation by $b$ is therefore transitive on $\mathbf Z/2k\mathbf Z$.

Consequently $S+b\subseteq S$ is impossible: on a finite group that inclusion would imply equality, and transitivity would then force $S$ to be empty or the entire group.

Hence there is an index
$$
T\le n\le T+2k-1
$$
such that
$$
\boxed{r_n=0,\qquad r_{n-b}=1.}
\tag{15}
$$
The value $r_{n-b}$ is interpreted consistently using the established $2k$-periodicity; all the necessary indices are at least $M$.

This is the odd-cycle obstruction.

## 5. The derivative drift gives the contradiction within $D$ coefficients

Apply (12) twice:
$$
\begin{aligned}
d_{m+k}&=-r_{m+k-b}-d_m,\\
d_{m+2k}
&=-r_{m+2k-b}-d_{m+k}\\
&=d_m+r_{m+k-b}-r_{m+2k-b}.
\end{aligned}
$$
Using (13),
$$
\boxed{
d_{m+2k}-d_m=1-2r_{m-b}.
}
\tag{16}
$$

For the index $n$ in (15), periodicity gives
$$
r_{n+2\ell k}=0,\qquad
r_{n+2\ell k-b}=1.
$$
Therefore
$$
d_{n+2\ell k}=d_n-\ell.
\tag{17}
$$

All that remains is to bound how many repetitions are needed.

Iterating (12) from the zero initial conditions gives
$$
d_n
=
-\sum_{\substack{j\ge0\\n-b-jk\ge0}}
(-1)^j r_{n-b-jk}.
$$
Since each $r_i$ is $0$ or $1$,
$$
|d_n|
\le
\left\lfloor\frac{n-b}{k}\right\rfloor+1.
\tag{18}
$$

Our chosen index satisfies
$$
\begin{aligned}
n
&\le M+b+2k-1\\
&=(b+1)k+b^2-1\\
&<(2b+1)k,
\end{aligned}
$$
because $k>b$. Thus
$$
d_n\le2b+1.
\tag{19}
$$

Set $\ell=2b+2$. Equation (17) now yields
$$
d_{n+2(2b+2)k}\le-1.
\tag{20}
$$
But the corresponding constant coefficient is zero:
$$
r_{n+2(2b+2)k}=0.
$$
This contradicts (9), which requires its derivative to be nonnegative.

Finally, every index used is available:
$$
n+2(2b+2)k
<
(6b+5)k
<
6(b+1)k=D.
$$
This proves the theorem. $\square$

## 6. What has now been established universally

The proof has three components, each valid without a list of cases:

$$
\boxed{
\begin{gathered}
\text{A binomial coefficient dominates all possible cancellations}\\
\Downarrow\\
\text{symbolic zero coefficients disappear after a bounded degree}\\
\Downarrow\\
\text{small-$a$ feasibility forces an all-one product stretch}\\
\Downarrow\\
\text{a complementary $2k$-periodic binary pattern}\\
\Downarrow\\
\text{odd-cycle obstruction and a negative derivative.}
\end{gathered}}
$$

This closes the logical gap in our initial small-$a$ argument. Previously, we assumed the periodic tail and then derived its impossibility. Now the periodic tail itself is forced by an explicit algebraic lemma.

Oddness enters at one precise point:
$$
(b,2k)=1.
$$
For even $b$ with $(b,k)=1$, translation by $b$ instead preserves the two parity classes. A set $S$ consisting of one parity class satisfies both the invariance condition and the complementary-shift condition. The argument therefore does not produce a contradiction in that orientation.

The elementary exponent reductions are also available. If $d=(b,k)$, writing
$$
Q(x)=\sum_{r=0}^{d-1}x^rQ_r(x^d)
$$
reduces to the coprime pair $(b/d,k/d)$; when $b$ is odd, $b/d$ remains odd. The case $b/d=1$ is the elementary middle-exponent-$1$ argument. If $k<b$, the leading coefficient $a q_{\deg Q}=1$ contradicts $q_{\deg Q}\le1$; if $k=b$, the coefficient $1+a$ already gives a contradiction.

Thus the small-parameter conclusion genuinely covers **every odd middle exponent**, not just prime exponents or specially chosen congruence classes.

## 7. Why this does not yet prove the whole interval

The remaining obstacle is now specific.

For small $a$, the height bound guarantees that a nonzero integer polynomial $p_n$ cannot vanish at $a$. Therefore an actual zero coefficient must be a **polynomial identity**, and Lemma 1 controls it.

For a general algebraic $a\in(0,1)$, we can have
$$
p_n(a)=0
\qquad\text{while}\qquad
p_n(t)\not\equiv0.
\tag{21}
$$
Such zeros can permit a new zero product digit. The eventual all-one argument then no longer applies.

This is not merely a technical issue about estimating the negative-binomial kernel. It is a question about **exceptional algebraic zeros and the continuations they permit**. In the existing computational framework, those exceptional algebraic conditions are retained and handled separately rather than discarded when a generic recurrence is obtained.

The correct universal operator identity makes the missing term explicit. Put
$$
A=I+aE_b,\qquad K=E_k,
$$
and, for odd $b$,
$$
\mathcal T_b
=
A^{b-1}-A^{b-2}K+\cdots+K^{b-1}.
$$
Then
$$
(A+K)\mathcal T_b=A^b+K^b,
$$
so the recurrence gives
$$
\boxed{
(A^b+K^b)q=\mathcal T_b c.
}
\tag{22}
$$

Let
$$
z_n=1-c_n,
$$
extending the sequences to all integers in the natural way. Then
$$
\boxed{
(A^b+K^b)q
=
\rho_b(a)\mathbf1-\mathcal T_b z,
\qquad
\rho_b(a)=\frac{(1+a)^b+1}{2+a}.
}
\tag{23}
$$

The term $\mathcal T_b z$ accounts for zero product digits and the initial boundary. It cannot simply be dropped. Although $z\ge0$, the operator $\mathcal T_b$ has alternating signs, so it is not positivity-preserving.

Accordingly, a complete proof needs to control these terms using the accompanying constraints
$$
z_n=1
\quad\Longrightarrow\quad
q_n=q_{n-b}=q_{n-k}=0.
\tag{24}
$$
The negative-binomial semigroup identity alone does not provide that control.

That is the remaining task—not another finite list of terminal sign polynomials, and not an assumption that all product digits stay $1$.

## 8. Exact supplementary checks

I also implemented an exact polynomial-germ check: it treats $a$ as tending to $0^+$, uses integer polynomial coefficients, and retains both choices whenever the relevant polynomial is identically zero. It uses no numerical root approximations.

The checks agree with the theorem for the tested odd pairs, including $(b,k)=(9,19)$: all 68,294 infinitesimal branches die, with the latest contradiction at degree $341$. The even control case $(2,5)$ retains a branch through the tested depth. **These are checks of the small-$a$ mechanism, not certificates for the entire parameter interval.**

[Exact small-parameter checker](odd_b_small_parameter_check.py)

**The resulting status is therefore stronger, but narrower, than our earlier proposed closure:** we now have a complete universal proof of the odd-$b$ small-parameter obstruction, including the previously missing forced-tail theorem. A proof for all $0<a<1$ still requires a uniform treatment of the exceptional algebraic zero configurations in (21)–(24).
