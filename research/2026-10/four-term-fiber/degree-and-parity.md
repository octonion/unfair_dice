# Total degree, parity filtering and the one-variable generating function

## 1. Exact degree collapse

Write
$$
P(x)=ax^p+bx^q+x^k.
$$
There is a unique $\rho>0$ such that
$$
P(\rho)=a\rho^p+b\rho^q+\rho^k=1.
\tag{1}
$$
Set
$$
\pi_p=a\rho^p,\qquad
\pi_q=b\rho^q,\qquad
\pi_k=\rho^k.
$$
These are probabilities. Let $X$ take the values $p,q,k$ with probabilities
$\pi_p,\pi_q,\pi_k$, and let
$$
S_d=X_1+\cdots+X_d.
$$

For a point $\nu=(i,j,\ell)$ on the fiber
$$
pi+qj+k\ell=N,\qquad d=i+j+\ell,
$$
we have
$$
\begin{aligned}
K(i,j,\ell)
&=\frac{d!}{i!j!\ell!}a^ib^j\\
&=\rho^{-N}
\frac{d!}{i!j!\ell!}
\pi_p^i\pi_q^j\pi_k^\ell.
\end{aligned}
$$
Consequently the scalar degree packet is exactly
$$
\boxed{
P_d(N)
:=\sum_{\substack{pi+qj+k\ell=N\\i+j+\ell=d}}K(i,j,\ell)
=\rho^{-N}\Pr(S_d=N).
}
\tag{2}
$$

Therefore
$$
\boxed{
[x^N]\frac1{1+ax^p+bx^q+x^k}
=
\rho^{-N}\sum_{d\ge0}(-1)^d\Pr(S_d=N).
}
\tag{3}
$$

So the two-dimensional fiber character has collapsed exactly to a one-dimensional alternating sum in the random-walk time $d$.

This also explains why the failure of exact log-concavity of $P_d(N)$ is not fatal. Those packets are lattice local probabilities, and small-scale arithmetic effects can destroy exact log-concavity while their central limit profile is still Gaussian.

## 2. The arithmetic makes the reduction even sharper

Assume first
$$
\gcd(p,q,k)=1;
$$
otherwise divide out the common gcd.

Put
$$
g=\gcd(q-p,k-p).
\tag{4}
$$
Every realization of $S_d$ satisfies
$$
S_d\equiv pd\pmod g.
$$
Moreover
$$
\gcd(p,g)=\gcd(p,q-p,k-p)=1.
$$
Hence, for fixed $N$, every nonzero packet has
$$
d\equiv p^{-1}N\pmod g.
\tag{5}
$$

There are now two cases.

If $g$ is even, then $q-p$ and $k-p$ are even, so $p,q,k$ have the same parity; after the gcd reduction they are all odd. Then
$$
d\equiv N\pmod2
$$
on the entire fiber, and therefore
$$
[x^N]A^{-1}=(-1)^N\sum_{\nu\in\mathcal F_N}K(\nu).
$$
There is **no theta cancellation at all**.

Thus the only interesting case is mixed parity. Then $g$ is odd.

Choose $d_N$ satisfying (5). Every admissible degree is
$$
d=d_N+gm,
$$
and, because $g$ is odd,
$$
(-1)^d=(-1)^{d_N}(-1)^m.
$$
Hence the exact identity is
$$
\boxed{
[x^N]A^{-1}
=
(-1)^{d_N}\rho^{-N}
\sum_{m\in\mathbb Z}
(-1)^m\Pr(S_{d_N+gm}=N).
}
\tag{6}
$$

That is already the desired one-dimensional antiperiodization.

## 3. Its limiting kernel is exactly Dvorsky's $\Phi_\kappa$

Let
$$
\mu=\mathbb EX,\qquad \sigma^2=\operatorname{Var}(X),
$$
and put
$$
d_*=\frac N\mu,\qquad
\tau=\frac{\sigma\sqrt N}{\mu^{3/2}}
=\frac{\sigma\sqrt{d_*}}{\mu}.
\tag{7}
$$
Thus $\tau$ is the standard deviation of the degree $d$ when one conditions heuristically on $S_d=N$.

Define the normalized degree spacing
$$
\boxed{\kappa=\frac g\tau}
\tag{8}
$$
and choose the representative $d_N$ so that
$$
y=\frac{N/\mu-d_N}{\tau}
\in[-\kappa/2,\kappa/2].
\tag{9}
$$

The lattice local limit theorem gives, in the central window,
$$
\Pr(S_d=N)
=
\frac{g}{\sigma\sqrt{2\pi d_*}}
\exp\!\left[-\frac{(d-d_*)^2}{2\tau^2}\right]
\left(1+O(d_*^{-1/2})\right).
\tag{10}
$$
For $d=d_N+gm$,
$$
\frac{d-d_*}{\tau}=m\kappa-y.
$$
Substituting (10) into (6) therefore gives
$$
\boxed{
[x^N]A^{-1}
\sim
(-1)^{d_N}\rho^{-N}
\frac{\kappa}{\mu\sqrt{2\pi}}\,
\Phi_\kappa(y),
}
\tag{11}
$$
where
$$
\Phi_\kappa(y)
=
\sum_{m\in\mathbb Z}
(-1)^m e^{-(y+m\kappa)^2/2}.
\tag{12}
$$

This is **literally Dvorsky's theta kernel**, not a new genus-two theta function.

Dvorsky proves
$$
\Phi_\kappa(y)>0
\quad(|y|<\kappa/2),
\qquad
(\log\Phi_\kappa)''(y)<-1
\quad(|y|<\kappa/2).
\tag{13}
$$


Thus, away from the boundary zeros,
$$
\boxed{
\operatorname{sgn}[x^N]A^{-1}=(-1)^{d_N}
}
\tag{14}
$$
in the theta range, and the same strict logarithmic-curvature mechanism used by Dvorsky is available.

The C$^2$ transfer is standard here: the lattice Edgeworth expansion for the three-point law $X$, differentiated through two scaled finite differences in $d$, gives
$$
\mathcal F_N=\Phi_\kappa+O(d_*^{-1/2})
\quad\text{in }C^2
\tag{15}
$$
whenever $\kappa$ remains in the genuine multiple-packet range and the standardized cumulants stay bounded. Boundary cases where one of $\pi_p,\pi_q,\pi_k$ tends to zero reduce to the lower-term problem.

So the analogue of Dvorsky's Theorem 7.2 is a **one-dimensional lattice Edgeworth estimate**, not a two-dimensional theta theorem.

## 4. There is also an exact spectral formulation

This makes the very-small-$\kappa$ regime accessible without trying to resolve exponentially small cancellation from a crude local CLT.

Set
$$
f(x)=\pi_p x^p+\pi_qx^q+\pi_kx^k
$$
and
$$
u_d(N)=\Pr(S_d=N).
$$
Then
$$
H_N(z):=\sum_{d\ge0}u_d(N)z^d
=[x^N]\frac1{1-zf(x)}.
\tag{16}
$$

Let
$$
z_0=e^{i\pi/g}.
$$
Because $u_d(N)$ is supported on $d=d_N+gm$,
$$
\boxed{
\sum_m(-1)^m u_{d_N+gm}(N)
=
z_0^{-d_N}H_N(z_0).
}
\tag{17}
$$

Thus even the alternating periodization has an exact **one-variable rational spectral representation**.

Let
$$
L(s)=\log f(e^s).
$$
Then
$$
L'(0)=\mu,\qquad L''(0)=\sigma^2.
$$
For a low odd frequency $\omega$, define $s(\omega)$ by
$$
L(s(\omega))=-i\omega.
\tag{18}
$$
Its expansion is
$$
s(\omega)
=
-\frac{i\omega}{\mu}
+\frac{\sigma^2}{2\mu^3}\omega^2
+i\,\frac{3\sigma^4-\mu\gamma_3}{6\mu^5}\omega^3
+O(\omega^4),
\tag{19}
$$
where $\gamma_3=\mathbb E(X-\mu)^3$.

A residue calculation gives the principal odd-harmonic contributions in the form
$$
\frac{\exp\{-Ns(\omega)-id_N\omega\}}
     {L'(s(\omega))}.
\tag{20}
$$
At
$$
\omega_m=\frac{(2m+1)\pi}{g}
$$
the quadratic term in (19) is
$$
-\frac{\sigma^2N}{2\mu^3}\omega_m^2
=
-\frac{(2m+1)^2\pi^2}{2\kappa^2},
\tag{21}
$$
which is exactly the Fourier exponent of (12).

So the theta Fourier series is not merely a heuristic CLT: it is the low-frequency expansion of an exact root/residue decomposition.

For $\kappa<2$, the first conjugate pair can instead be retained **exactly**:
$$
T_N
=
2\Re\!\left[
\frac{e^{-Ns(\pi/g)-id_N\pi/g}}
     {L'(s(\pi/g))}
\right]
+\text{higher modes}.
\tag{22}
$$
At Gaussian order the next pair is smaller by
$$
\exp\!\left(-\frac{4\pi^2}{\kappa^2}\right),
\tag{23}
$$
which is already $<5.2\times10^{-5}$ at $\kappa=2$. This is precisely the analogue of Dvorsky's first-harmonic regime.
