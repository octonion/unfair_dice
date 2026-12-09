# Multinomial fibers for four-term factors and gaps in the product

The October investigation weighted each representation of an exponent in the reciprocal of a four-term factor by its multinomial coefficient. It recorded a [strict log-concavity proof](mixed-direction-proof.md) along mixed-sign lattice directions, a [total-degree reduction and parity filter](degree-and-parity.md), and a [draft spectral argument](spectral-draft.md). The nondegenerate spectral analysis is distinct from the sparse and nearly deterministic cases. The full uniform four-term statement was open in this investigation. A separate [two-output-gap reduction](two-output-gaps.md) states exactly what a pair of distinct reciprocal zeros would prove.

The original simple-pole formula had its overall sign reversed. For $H_N(w)=[z^N](1-wf(z))^{-1}$ and a simple root $wf(\zeta)=1$, the contribution is
$$
\frac{\zeta^{-N-1}}{w f'(\zeta)}.
$$
The residue of the integrand at the pole has the opposite sign to its contribution to the Taylor coefficient. The example $1+f(z)=(1+z/3)(1+z/4)(1+z/5)$ has $f(1)=1$. The three contributions for $w=-1$ sum to $H_0=1$; reversing their signs gives $-1$. The proof of directional log-concavity uses a factorial ratio and is independent of this correction. The spectral manuscript records the proposed asymptotics; the exact coefficient check does not verify the claimed uniform error estimates.

Run `python3 verify.py` to compare mixed-direction multinomial weights, enumerate the two-gap defect identity, and compare the pole sum with the Taylor recurrence in this three-step example.
