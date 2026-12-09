# Spectral expansion and the proposed three-anchor argument

This historical asymptotic argument requires the nondegeneracy and error hypotheses it invokes. The sign of the simple-pole expression in (29) and (30) has been corrected. See the [scope and exact checks](README.md).

## 1. Exact spectral formula: (20) is not asymptotic

Let
$$
f(z)=\pi_pz^p+\pi_qz^q+\pi_kz^k,
\qquad
L(s)=\log f(e^s).
$$
For $S_d=X_1+\cdots+X_d$,
$$
[x^N]A(x)^{-1}
=
\rho^{-N}\sum_{d\ge0}(-1)^d\Pr(S_d=N).
\tag{26}
$$

For fixed $N$, $S_d=N$ implies
$$
pd\equiv N\pmod h.
$$
Choose $d_N$ in that residue class. When $h$ is odd,
$$
d=d_N+hm
\quad\Longrightarrow\quad
(-1)^d=(-1)^{d_N}(-1)^m.
\tag{27}
$$
(The even-$h$ case has constant parity on the fiber and needs no theta cancellation.)

Put
$$
w=e^{i\pi/h},\qquad
H_N(w):=[z^N]\frac1{1-wf(z)}.
$$
Since $w^{d_N+hm}=w^{d_N}(-1)^m$,
$$
\sum_m(-1)^m\Pr(S_{d_N+hm}=N)
=
w^{-d_N}H_N(w).
\tag{28}
$$

Now take the residues of $1/(1-wf(z))$. If $wf(\zeta)=1$ and the root is simple,
$$
H_N(w)
=
\sum_{wf(\zeta)=1}
\frac{\zeta^{-N}}{\zeta w f'(\zeta)}.
\tag{29}
$$
If $\zeta=e^s$, then
$$
\zeta w f'(\zeta)
=
\frac{\zeta f'(\zeta)}{f(\zeta)}
=
L'(s).
$$
Hence every branch contributes **exactly**
$$
\boxed{
\frac{e^{-Ns}}{L'(s)}.
}
\tag{30}
$$

This is the rigorous version of (20). Multiple roots follow by the usual limiting/Hermite-residue form.

Dvorsky's argument uses exactly the same general strategy—root-of-unity filtering followed by comparison of an exact finite Fourier representation with a theta Fourier series.

---

## 2. Uniform expansion of the central branches

Let $s(\omega)$ be the inverse branch
$$
L(s(\omega))=-i\omega,\qquad s(0)=0.
$$
Writing $\kappa_3=E(X-\mu)^3$, direct inversion of the cumulant expansion gives
$$
\boxed{
s(\omega)
=
-\frac{i\omega}{\mu}
+\frac{\sigma^2}{2\mu^3}\omega^2
+i\frac{3\sigma^4-\mu\kappa_3}{6\mu^5}\omega^3
+O(C_4\omega^4),
}
\tag{31}
$$
where $C_4$ may be bounded by a polynomial in the first four absolute centered moments divided by appropriate powers of $\mu$.

Set
$$
d_*=\frac N\mu,\qquad
\tau=\frac{\sigma\sqrt{d_*}}{\mu},\qquad
\kappa=\frac h\tau,
\tag{32}
$$
and for the odd harmonics
$$
\omega_m=\frac{(2m+1)\pi}{h},\qquad
t_m=\tau\omega_m=\frac{(2m+1)\pi}{\kappa}.
\tag{33}
$$

Then (31) gives
$$
N\left(s(\omega_m)+\frac{i\omega_m}{\mu}\right)
=
\frac{t_m^2}{2}
+
\frac{i}{\sqrt{d_*}}
\frac{3\sigma/\mu-\gamma_3}{6}t_m^3
+
O\!\left(\frac{C(1+|t_m|^4)}{d_*}\right),
\tag{34}
$$
where
$$
\gamma_3=\frac{\kappa_3}{\sigma^3}.
$$
Likewise,
$$
\frac{\mu}{L'(s(\omega_m))}
=
1+
O\!\left(
\frac{\sigma}{\mu\sqrt{d_*}}|t_m|
+
\frac{C(1+t_m^2)}{d_*}
\right).
\tag{35}
$$

Combining (34) and (35),
$$
\boxed{
\frac{\mu}{L'(s(\omega_m))}
e^{-N(s(\omega_m)+i\omega_m/\mu)}
=
e^{-t_m^2/2}
\left(1+E_{m,N}\right),
}
\tag{36}
$$
with
$$
|E_{m,N}|
\le
C e^{c|t_m|^4/d_*}
\left[
\frac{(\sigma/\mu+|\gamma_3|)(|t_m|+|t_m|^3)}
{\sqrt{d_*}}
+
\frac{C_4(1+|t_m|^6)}{d_*}
\right].
\tag{37}
$$

Because multiplication by $t_m^j$, $j\le2$, is still summable against $e^{-t_m^2/2}$, this immediately yields $C^2$ convergence.

More precisely, fix
$$
0<\kappa_-<\kappa_+<\infty.
$$
In any parameter range satisfying
$$
\kappa_-\le\kappa\le\kappa_+,
\tag{38}
$$
together with
$$
\frac{\sigma/\mu+|\gamma_3|}{\sqrt{d_*}}
+\frac{C_4}{d_*}\longrightarrow0,
\tag{39}
$$
and a uniform aperiodicity condition for the noncentral roots, the exact spectral interpolation $F_N$ satisfies
$$
\boxed{
\|F_N-\Phi_\kappa\|_{C^2}
\le C_{\kappa_-,\kappa_+}\epsilon_N,
}
\tag{40}
$$
where
$$
\epsilon_N
=
\frac{\sigma/\mu+|\gamma_3|}{\sqrt{d_*}}
+\frac{C_4}{d_*}
+
E_{\rm remote}.
\tag{41}
$$
Here
$$
\Phi_\kappa(y)
=
\sum_{\ell\in\mathbb Z}
(-1)^\ell e^{-(y+\ell\kappa)^2/2}.
\tag{42}
$$

The remote-root term is exponentially small in the genuine three-point bulk. Indeed
$$
1-|\varphi(t)|^2
=
2\sum_{i<j}\pi_i\pi_j
\{1-\cos((e_i-e_j)t)\},
\tag{43}
$$
and Bezout applied to
$$
\frac{q-p}{h},\qquad\frac{k-p}{h}
$$
gives a quantitative spectral gap away from the $h$ lattice frequencies. Thus, if
$$
\eta=\min(\pi_p,\pi_q,\pi_k),\qquad
R=\frac{k-p}{h},
$$
one obtains, with absolute $c>0$,
$$
E_{\rm remote}
\le
C\exp\!\left(-c\,\frac{\eta^2d_*}{R^2}\right)
\tag{44}
$$
after the standard central/tail Fourier split. Constants are not optimized.

So (15) is proved uniformly on every genuinely three-point diffusive parameter range. Dvorsky proves the analogous $C^2$ transfer by comparing exact Fourier multipliers termwise to the Gaussian ones; the mechanism is the same.

---

# 3. The prefix multiplier requires one correction

This is where the previous answer was too quick.

The three anchors are coefficients of
$$
B(x)=\frac1{(1-x)A(x)},
$$
not $1/A(x)$.

If
$$
s_0=\frac1{A(1)}=\frac1{2+a+b},
$$
then, for simple zeros $\alpha$ of $A$,
$$
\boxed{
b_M
=
s_0+
\sum_{A(\alpha)=0}
\frac{\alpha^{-M}}
{(1-\alpha)L_\alpha},
}
\tag{45}
$$
where
$$
L_\alpha=\frac{\alpha P'(\alpha)}{P(\alpha)}.
$$

Thus $1/(1-\alpha)$ really is a mode-dependent multiplier. It cannot globally be discarded.

But the **three anchors remove precisely the dangerous part** when taken pairwise.

At the first product zero $N>k$,
$$
b_{N-p}=b_{N-q}=b_{N-k}=0.
\tag{46}
$$
Put
$$
L_1=q-p,\qquad L_2=k-q.
$$
Subtracting the first two anchor equations and using (45),
$$
0
=
\sum_\alpha
\frac{\alpha^{-(N-p)}(1-\alpha^{L_1})}
{(1-\alpha)L_\alpha}
=
\sum_\alpha
\frac{\alpha^{-(N-p)}S_{L_1}(\alpha)}
{L_\alpha},
\tag{47}
$$
where
$$
S_m(z)=1+z+\cdots+z^{m-1}.
$$
Similarly,
$$
0
=
\sum_\alpha
\frac{\alpha^{-(N-q)}S_{L_2}(\alpha)}
{L_\alpha}.
\tag{48}
$$

Now write
$$
L_1=hr,\qquad L_2=hs,\qquad \gcd(r,s)=1.
\tag{49}
$$
Then the exact factorization
$$
\boxed{
S_{hr}(\alpha)
=
S_h(\alpha)\,
(1+\alpha^h+\cdots+\alpha^{h(r-1)})
}
\tag{50}
$$
and its $s$-analogue show that both anchor-difference equations have the **same cyclic factor $S_h(\alpha)$**.

Moreover, for every central root
$$
\alpha=\rho\zeta e^{s(\omega)},\qquad \zeta^h=1,
$$
we have
$$
\boxed{
\alpha^h=\rho^h e^{h s(\omega)},
}
\tag{51}
$$
which is independent of the rotation $\zeta$.

This is the exact reason the residual problem is one-dimensional.

So the correct statement is slightly stronger and cleaner than my previous formulation:

> The inverse spectrum is a one-dimensional theta spectrum.
> The three prefix anchors, after pairwise subtraction, are two polynomial transforms of one common one-dimensional spectrum in the single variable $z=\alpha^h$.

No genuinely two-dimensional theta function remains.

---

# 4. Eliminating the theta resonances

The anchor phases from (24) are
$$
\Delta_{pq}
=
\frac{q-p}{\mu\tau},
\qquad
\Delta_{qk}
=
\frac{k-q}{\mu\tau}.
\tag{52}
$$
Since
$$
\kappa=\frac h\tau,
$$
these become
$$
\boxed{
\frac{\Delta_{pq}}{\kappa}=\frac r\mu,
\qquad
\frac{\Delta_{qk}}{\kappa}=\frac s\mu.
}
\tag{53}
$$

In the $C^2$-theta regime, an anchor which is a zero of the nonnegative cofactor is a discrete global minimum of $b_M$. After the common freezing/normalization, strong curvature of the theta high component forces each such anchor into an $O(\epsilon_N+\text{mesh})$-neighborhood of the appropriate repeated extremum.

Dvorsky's theta kernel satisfies
$$
(\log\Phi_\kappa)''<-1
$$
throughout its positive component, so these extrema are isolated and quantitatively stable.

Therefore a three-anchor configuration can survive the limit only if both adjacent phase displacements are integral theta spacings:
$$
\frac r\mu=m,\qquad
\frac s\mu=n
\tag{54}
$$
for integers $m,n$ (with an additional parity restriction if one keeps track of positive versus negative extrema; we do not even need it).

But $\gcd(r,s)=1$. Choose integers $u,v$ with
$$
ur+vs=1.
$$
Then (54) gives
$$
\frac1\mu=um+vn\in\mathbb Z.
\tag{55}
$$
On the other hand
$$
\mu
=
p\pi_p+q\pi_q+k\pi_k
>p\ge1,
\tag{56}
$$
because $\pi_k=\rho^k>0$.

Hence
$$
0<\frac1\mu<1,
$$
contradicting (55).

Thus:

$$
\boxed{\text{There are no genuine three-anchor theta resonances.}}
\tag{57}
$$

This is the clean arithmetic payoff of having **three** anchors. Two anchors only impose one rational phase condition; three adjacent gaps give two, and coprimality collapses them to the impossible assertion $1/\mu\in\mathbb Z$.

There is also a quantitative version. If
$$
\left|\frac r\mu-m\right|\le\delta,\qquad
\left|\frac s\mu-n\right|\le\delta,
$$
then
$$
\operatorname{dist}\!\left(\frac1\mu,\mathbb Z\right)
\le (|u|+|v|)\delta
\le (r+s)\delta.
\tag{58}
$$
Thus three anchors are impossible as soon as the total theta/freezing error is smaller than
$$
\boxed{
\frac{1}{2(r+s)}
\operatorname{dist}\!\left(\frac1\mu,\mathbb Z\right).
}
\tag{59}
$$

Since $\mu>1$,
$$
\operatorname{dist}(1/\mu,\mathbb Z)
=
\min\left\{\frac1\mu,1-\frac1\mu\right\}.
\tag{60}
$$

---

## 5. What this actually closes

This closes the **bulk multiple-packet theta range** and proves the exact residue formula needed for the first-harmonic analysis. The scalar packet's failure of exact log-concavity is irrelevant there: the Gaussian/theta transfer is controlled spectrally, while the original fiberwise log-concavity remains available in the sparse range.

There is, however, one genuine boundary that should not be hidden under the phrase “uniform over all parameters.” If parameters vary so that
$$
\mu\downarrow1
\tag{61}
$$
at the same rate as the error in (40), the quantitative gap (60) collapses. Necessarily
$$
p=1,\qquad
\pi_q+\pi_k\to0,
\tag{62}
$$
so the three-point walk is degenerating to the deterministic face $X\equiv1$. In that regime the ordinary three-point Edgeworth expansion is not the uniform limiting object; the correct object is a rare-letter/Poisson packet (and, depending on scale, the exact first harmonic from (30)).

So I would now divide the proof into exactly three regimes:

1. **Three-point diffusive/theta:** closed by (26)–(60).
2. **Sparse/single-packet:** use the directional fiber log-concavity theorem already proved.
3. **Near-deterministic face $p=1,\mu\downarrow1$:** treat by a Poisson rare-letter expansion/direct recurrence. This is now the only asymptotic boundary left by this route, apart from the already identified finite two-anchor window $q<N<k$.

The main requested result is therefore achieved with one qualification: the feared “resonance family” does **not** survive. The remaining obstruction is a different degeneration of the probability simplex, not a two-dimensional theta problem.
