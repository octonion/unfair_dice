# Requires cypari2 (PARI/GP). Usage: python -I scan.py 16 > scan_results.txt
# Exploratory structural scan; not part of verify_all.py. All degrees are below the
# published verification through product degree 66.
"""Cubic Galois-orbit filter for 0-1 polynomials (exploratory scan)."""
import sys, time, itertools
from collections import Counter
import numpy as np
import cypari2

pari = cypari2.Pari()
pari.allocatemem(2 * 10**9)
TOL = 1e-9


def coeffs(pol, var='x'):
    """Ascending coefficient list of a PARI polynomial (entries may be polmods)."""
    n = int(pari.poldegree(pol, var))
    return [pari.polcoef(pol, i, var) for i in range(n + 1)]


def ev(c, y0):
    """Evaluate a rational number or polmod in y at complex y0."""
    c = pari.lift(c)
    if str(pari.type(c)) == 't_POL':
        return complex(pari.substpol(c, 'y', y0))
    return complex(c)


def mul(p, q):
    return np.convolve(p, q)


def div(c, a):
    q, r = np.polydiv(np.asarray(c, complex)[::-1], np.asarray(a, complex)[::-1])
    assert np.max(np.abs(r)) < 1e-7 if r.size else True
    return q[::-1]


def analyse(c, P, g, others):
    """All candidate A taking a proper K-part of P plus whole rational factors."""
    K = pari.nfinit(g)
    yroots = pari.polroots(g)
    yreal = [r for r in yroots if abs(complex(r).imag) < 1e-12][0]
    ycplx = [r for r in yroots if complex(r).imag > 1e-12][0]
    kfac = pari.nffactor(K, P)
    kpolys = [kfac[0][i] for i in range(int(pari.matsize(kfac)[0]))]
    results = []
    for r in range(1, len(kpolys)):
        for sub in itertools.combinations(range(len(kpolys)), r):
            Freal, Fcplx = np.array([1.0 + 0j]), np.array([1.0 + 0j])
            for i in sub:
                cs = coeffs(kpolys[i])
                Freal = mul(Freal, [ev(z, yreal) for z in cs])
                Fcplx = mul(Fcplx, [ev(z, ycplx) for z in cs])
            for mult in itertools.product(*[range(e + 1) for _, e in others]):
                R = np.array([1.0 + 0j])
                for (Q, e), k in zip(others, mult):
                    for _ in range(k):
                        R = mul(R, [complex(z) for z in coeffs(Q)])
                A, As = mul(Freal, R), mul(Fcplx, R)
                B, Bs = div(c, A), div(c, As)
                A, B = A.real, B.real
                Apos = A.min() > -TOL
                Bpos = B.min() > -TOL
                q = np.convolve(A, B[::-1])
                qs = np.convolve(As, Bs[::-1])
                N = int(sum(c))
                M = int(np.sum(np.abs(q) > 1e-7))
                excess = float(np.sum(np.abs(qs) ** 2) - N)
                assert 3 * (M - N) <= 2 * excess + 1e-6, (c, M, N, excess)
                results.append(dict(Apos=Apos, Bpos=Bpos, minB=float(B.min()),
                                    minA=float(A.min()), M=M, N=N, excess=excess))
    return results


def scan(Dmax):
    t0 = time.time()
    rows = []
    for D in range(3, Dmax + 1):
        stats = Counter()
        best = None
        for mid in itertools.product((0, 1), repeat=D - 1):
            c = [1, *mid, 1]
            stats['C'] += 1
            C = pari.Pol(c[::-1])
            fa = pari.factor(C)
            facs = [(fa[0][i], int(fa[1][i])) for i in range(int(pari.matsize(fa)[0]))]
            passed = False
            for idx, (P, e) in enumerate(facs):
                p = int(pari.poldegree(P))
                if e != 1 or p % 3:
                    continue
                for sf in pari.nfsubfields(P, 3):
                    g = pari.substpol(sf[0], 'x', 'y')
                    if int(pari.polsturm(g)) != 1:
                        continue
                    passed = True
                    stats['P'] += 1
                    others = facs[:idx] + facs[idx + 1:]
                    for res in analyse(c, P, g, others):
                        stats['cand'] += 1
                        stats['Apos'] += res['Apos']
                        stats['both'] += res['Apos'] and res['Bpos']
                        if res['Apos'] and (best is None or res['minB'] > best[0]):
                            best = (res['minB'], c, res['excess'], res['M'] - res['N'])
            stats['pass'] += passed
        rows.append((D, stats, best))
        print(D, dict(stats), best and (round(best[0], 4), best[1], round(best[2], 3), best[3]),
              f"{time.time() - t0:.0f}s", flush=True)
    return rows


if __name__ == '__main__':
    scan(int(sys.argv[1]))
