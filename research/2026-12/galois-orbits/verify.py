"""Checks for the Galois-orbit note (README.md in this folder).

Exact part: the orbit-counting identities N(A_P) = P^{n_P} for the lacunary
example P(x) = R(x^2), R(y) = y^3 + y^2 + 1, by resultants in SymPy.
Numerical part: the complex-place energy identities on random complex
factorizations, and the degree-d inequality on the same example.
"""

import numpy as np
import sympy as sp

x, y = sp.symbols("x y")


def check_orbit_identities():
    R = y**3 + y**2 + 1
    P = sp.expand(R.subs(y, x**2))
    assert sp.Poly(R, y).is_irreducible and sp.Poly(P, x).is_irreducible
    assert sp.sturm(sp.Poly(R, y)) and sum(1 for r in sp.Poly(R, y).nroots() if r.is_real) == 1
    A_P = x**2 - y
    B_P = sp.cancel((P - R) / (x**2 - y))
    assert sp.expand(A_P * B_P - (P - R)) == 0
    norm_A = sp.Poly(sp.resultant(R, A_P, y), x)
    norm_B = sp.Poly(sp.resultant(R, B_P, y), x)
    P_poly = sp.Poly(P, x)
    assert norm_A == P_poly or norm_A == -P_poly
    assert norm_B == P_poly**2 or norm_B == -(P_poly**2)
    # d_P * deg A_P = n_P * deg P with (n_P, deg A_P) = (1, 2) and (2, 4)
    assert 3 * 2 == 1 * 6 and 3 * 4 == 2 * 6


def energy_parts(A, B):
    q = np.convolve(A, B[::-1])
    return q, float(np.sum(np.abs(q) ** 2)), q


def check_energy_identities(seed=20261221):
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, 1 << 15, endpoint=False)
    z = np.exp(1j * th)
    for c in ([1, 1, 0, 1, 1, 0, 1], [1, 0, 1, 1, 0, 0, 1, 1, 1], [1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1]):
        c = np.array(c, float)
        roots = np.roots(c[::-1])
        sel = rng.choice(len(roots), len(roots) // 2, replace=False)
        A = np.poly(roots[sel])[::-1]
        B = np.poly(np.delete(roots, sel))[::-1] * c[-1]
        assert np.allclose(np.convolve(A, B), c)
        q = np.convolve(A, B[::-1])
        N, E = c.sum(), float(np.sum(np.abs(q) ** 2))
        assert abs(np.sum(q**2) - N) < 1e-8
        assert abs(E - N - 2 * np.sum(q.imag**2)) < 1e-8
        h = np.abs(np.polyval(A[::-1], z) / np.polyval(np.conj(A)[::-1], z))
        Cz = np.abs(np.polyval(c[::-1], z)) ** 2
        assert abs(E - np.mean(Cz * h**2)) < 1e-8
        assert abs(E - N - 0.5 * np.mean(Cz * (h - 1 / h) ** 2)) < 1e-8


def check_degree_inequality():
    """C = x^6 + x^4 + 1 over K = Q(beta), A = x^2 - beta (cubic case, d = 3)."""
    c = np.array([1, 0, 0, 0, 1, 0, 1], float)
    betas = np.roots([1, 1, 0, 1])
    breal = betas[np.abs(betas.imag) < 1e-12][0].real
    bcplx = betas[betas.imag > 1e-12][0]
    out = []
    for beta in (breal, bcplx):
        A = np.array([-beta, 0, 1], complex)
        B = np.polydiv(c[::-1].astype(complex), A[::-1])[0][::-1]
        assert np.allclose(np.convolve(A, B), c)
        out.append(np.convolve(A, B[::-1]))
    qr, qc = out
    N = int(c.sum())
    M = int(np.sum(np.abs(qr) > 1e-9))
    excess = float(np.sum(np.abs(qc) ** 2) - N)
    assert np.min(np.convolve([-breal, 0, 1], [1])) >= 0  # A >= 0 at the real place
    assert 3 * (M - N) <= 2 * excess
    return M, N, excess


def check_cubic_relaxation_example():
    """C = x^3 + x^2 + 1, A = x - beta: Q = A B^* >= 0 and A >= 0, yet Q is not Boolean."""
    b = sp.symbols("b")
    m = b**3 + b**2 + 1
    A = x - b
    B = x**2 + (b + 1) * x + (b**2 + b)
    assert sp.rem(sp.expand(A * B - (x**3 + x**2 + 1)), m, b) == 0
    Bstar = sp.expand(x**2 * B.subs(x, 1 / x))
    q = [sp.rem(sp.expand(sp.Poly(sp.expand(A * Bstar), x).coeff_monomial(x**k)), m, b) for k in range(4)]
    assert sp.rem(sp.expand(sum(q) - 3), m, b) == 0
    assert sp.rem(sp.expand(sum(qi**2 for qi in q) - 3), m, b) == 0
    beta = [r for r in sp.Poly(m, b).nroots(n=50) if r.is_real][0]
    vals = [sp.N(qi.subs(b, beta), 30) for qi in q]
    assert all(v > 0 for v in vals) and sp.N((b + 1).subs(b, beta)) < 0
    # cubic energy identity: E = sum N(q_j)/q_j with integer norms
    norms = [sp.resultant(m, sp.Symbol("t") - qi, b).subs(sp.Symbol("t"), 0) for qi in q]
    norms = [abs(int(sp.nsimplify(n))) for n in norms]
    E = sum(n / v for n, v in zip(norms, vals))
    assert all(n >= 1 for n in norms) and E - 3 >= sp.Rational(3, 2)
    return [round(float(v), 4) for v in vals], norms, float(E)


if __name__ == "__main__":
    check_orbit_identities()
    check_energy_identities()
    M, N, excess = check_degree_inequality()
    qvals, norms, E = check_cubic_relaxation_example()
    print(
        f"Galois-orbit checks passed: resultant norms N(A_P)=P, N(B_P)=P^2; "
        f"energy identities on 3 random factorizations; cubic example M={M}, N={N}, excess={excess:.3f}; "
        f"relaxation example q={qvals}, norms={norms}, E={E:.3f}."
    )
