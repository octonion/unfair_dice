#!/usr/bin/env python3
"""Exact certificates for three spacing-five finite-completion obstructions.

Run: python verify_spacing5.py
Requires Python 3.10+ and SymPy. No floating-point sign tests are used.

This does NOT prove the entire spacing-five unfair-dice conjecture.
The certified statements, the arithmetic degree lemma, and the unit-birth
pruning lemmas are stated in spacing5_research_note.md.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from typing import Any

import sympy as sp

A = sp.symbols('a')
# Each triple denotes sign*x^(u*k+5*v) in (1-x^5)*R.
PROFILES = {
    'canonical': ((0,0,1),(1,0,1),(2,1,1),(3,1,1),(4,1,1)),
    'paired': ((0,0,1),(1,0,1),(2,0,1),(3,0,1),(4,1,1)),
    'mutant3': ((0,0,1),(1,0,1),(2,1,1),(3,0,1),
                (4,0,1),(4,1,-1),(4,2,1)),
}
CONFIG = {
    'canonical': {'JMAX':7, 'prefix':3, 'amax':F(1,2)},
    'paired': {'JMAX':13, 'prefix':2, 'amax':F(1,3)},
    'mutant3': {'JMAX':9, 'prefix':3, 'amax':F(1,2)},
}
K, M = 101, 19
assert 5*M+4 < K


def trim(poly: list[int]) -> list[int]:
    while poly and poly[-1] == 0:
        poly.pop()
    return poly


def addto(out: list[int], term: list[int], sign: int = 1) -> None:
    if len(out) < len(term):
        out.extend([0]*(len(term)-len(out)))
    for i, value in enumerate(term):
        out[i] += sign*value


def conv(a: list[int], b: list[int]) -> list[int]:
    out = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    return out


def digit(n: int, k: int, name: str) -> int:
    r = sum(sign for u,v,sign in PROFILES[name]
            if n >= u*k+5*v and (n-u*k) % 5 == 0)
    assert r in (0,1)
    return r


def coefficient_polynomials(k: int, stop: int, name: str) -> list[list[int]]:
    """Exact Z[a] recurrence, polynomials stored in ascending order."""
    q: list[list[int]] = []
    for n in range(stop+1):
        f = q[n-5] if n >= 5 else []
        g = q[n-k] if n >= k else []
        h = [0]*max(len(f)+1, len(g), 1)
        h[0] = digit(n,k,name)
        for i,value in enumerate(f): h[i+1] -= value
        for i,value in enumerate(g): h[i] -= value
        q.append(trim(h))
    return q


def factor_zero(poly: list[int]) -> tuple[tuple[int,...],int] | None:
    poly = trim(poly.copy())
    if not poly:
        return None
    v = next(i for i,x in enumerate(poly) if x)
    return tuple(poly[v:]), v


def interval_horner(poly: tuple[int,...], l: int, r: int,
                    den: int) -> tuple[int,int,int]:
    """Enclosure [lo/power,hi/power] on [l/den,r/den], using only integers."""
    assert 0 <= l <= r and den > 0
    lo = hi = poly[-1]
    power = 1
    for coef in reversed(poly[:-1]):
        power *= den
        if lo >= 0:
            lo,hi = lo*l+coef*power, hi*r+coef*power
        elif hi <= 0:
            lo,hi = lo*r+coef*power, hi*l+coef*power
        else:
            lo,hi = lo*r+coef*power, hi*r+coef*power
    return lo,hi,power


@lru_cache(None)
def rational_type(name: str, j: int, s: int, c: int):
    """Numerator of a bounded-degree approximation and its individual tails.

    n=j*k+s. s=95,...,99 also represents every later offset in that
    congruence class, as explained in the note. Denominator=(1+a)^(JMAX+1).
    """
    JMAX = CONFIG[name]['JMAX']
    D = [comb(JMAX+1,i) for i in range(JMAX+2)]
    numerator: list[int] = []
    tails: list[tuple[int,int]] = []
    for p in range(j+1):
        for u,v,sign in PROFILES[name]:
            alpha = j-p-u
            if (alpha*c+s) % 5:
                continue
            if alpha > 0:
                term = [comb(JMAX-p,i) for i in range(JMAX-p+1)]
                L = (alpha*K+s)//5-v
                tails.append((p,L))
            elif alpha == 0:
                assert s % 5 == 0
                L = s//5-v
                if L < 0:
                    continue
                if s >= 5*M:
                    term = [comb(JMAX-p,i) for i in range(JMAX-p+1)]
                    tails.append((p,L))
                else:
                    term = conv([(-1)**i*comb(p+i,p) for i in range(L+1)],D)
            else:
                continue
            addto(numerator,term,sign*(-1)**p)
    for p,L in tails:
        assert L >= p
    return tuple(trim(numerator)), tuple(tails)


@lru_cache(None)
def prepared_type(name: str, j: int, s: int, c: int):
    JMAX = CONFIG[name]['JMAX']
    amax = CONFIG[name]['amax']
    numerator,tails = rational_type(name,j,s,c)
    H = [comb(JMAX+1,i) for i in range(JMAX+2)]
    addto(H,list(numerator),-1)
    def prepare(poly):
        fv = factor_zero(poly)
        if fv is None: return None
        coefficients,v = fv
        assert all(L+1 >= v for p,L in tails)
        bound = (1+amax)**(JMAX+1)*sum(
            (F(comb(p+L+1,p))*amax**(L+1-v) for p,L in tails),F(0))
        return coefficients,v,bound,tails
    return prepare([-x for x in numerator]),prepare(H)


def type_positive(data, l: int, r: int, den: int, JMAX: int) -> bool:
    if data is None:
        return False
    coefficients,v,bound,tails = data
    lo,hi,power = interval_horner(coefficients,l,r,den)
    if lo <= 0:
        return False
    if lo*bound.denominator > bound.numerator*power:
        return True
    rho = F(r,den)
    bound = (1+rho)**(JMAX+1)*sum(
        (F(comb(p+L+1,p))*rho**(L+1-v) for p,L in tails),F(0))
    return lo*bound.denominator > bound.numerator*power


def uniform_walk(name: str, l: int, r: int, den: int, c: int):
    cfg = CONFIG[name]
    for j in range(cfg['JMAX']+1):
        for s in range(46 if j == cfg['JMAX'] else 5*M+5):
            neg,less = prepared_type(name,j,s,c)
            if type_positive(neg,l,r,den,cfg['JMAX']):
                return True,(j,s)
            if j > cfg['prefix'] or j == cfg['prefix'] and s > 0:
                d = sum(sign for u,v,sign in PROFILES[name]
                        if ((j-u)*c+s)%5 == 0
                        and (j > u or j == u and s >= 5*v))
                assert d in (0,1)
                if d == 0:
                    # These zero-to-one alternatives are excluded by the
                    # residue-four / paired residue-three unit-birth lemmas.
                    assert (j*c+s-4*c)%5 == 0 or (
                        name == 'paired' and j < 3 and (j*c+s-3*c)%5 == 0)
                elif not type_positive(less,l,r,den,cfg['JMAX']):
                    return False,(j,s)
    return False,('no negative witness',)


def uniform_certificate(name: str, maxdepth: int = 18) -> dict[str,Any]:
    amax = CONFIG[name]['amax']
    result = {}
    for c in range(1,5):
        stack = [(0,amax.numerator,amax.denominator,0)]
        intervals = []
        while stack:
            l,r,den,depth = stack.pop()
            ok,position = uniform_walk(name,l,r,den,c)
            if ok:
                intervals.append([l,r,den,list(position)])
            else:
                if depth >= maxdepth:
                    raise AssertionError((name,c,l,r,den,position))
                stack.extend([(l+r,2*r,2*den,depth+1),
                              (2*l,l+r,2*den,depth+1)])
        result[str(c)] = intervals
    return {'name':name,'K':K,'M':M,'prefix_multiplier':CONFIG[name]['prefix'],
            'amax':str(amax),'intervals':result,'success':True}


def gf2_gcd(a: int, b: int) -> int:
    """F_2 polynomials are encoded as nonnegative integers."""
    while b:
        r = a
        while r and r.bit_length() >= b.bit_length():
            r ^= b << (r.bit_length()-b.bit_length())
        a,b = b,r
    return a


def check_zero_alternative(q: list[list[int]], n: int, k: int, name: str) -> None:
    assert not q[n-5] and not q[n-k]
    residue = (n*pow(k,-1,5)) % 5
    if residue == 4:
        assert all(not q[t] for t in range(n%5,n,5))
    else:
        assert name == 'paired' and residue == 3 and n < 3*k
        assert q[2*k] == [1]
        assert all(not q[t] for t in range((2*k)%5,2*k,5))


def exact_negative_cover(q: list[list[int]], candidates: list[int],
                         amax: F, maxdepth: int = 22):
    tests = [(n,factor_zero([-v for v in q[n]])) for n in candidates]
    stack = [(0,amax.numerator,amax.denominator,0)]
    result = []
    while stack:
        l,r,den,depth = stack.pop()
        witness = None
        for n,data in tests:
            if data is not None and interval_horner(data[0],l,r,den)[0] > 0:
                witness = n
                break
        if witness is not None:
            result.append([l,r,den,witness])
        else:
            if depth >= maxdepth:
                raise AssertionError(('negative cover',l,r,den))
            stack.extend([(l+r,2*r,2*den,depth+1),(2*l,l+r,2*den,depth+1)])
    return result


def bounded_certificate(k: int, name: str, witness_types: list[tuple[int,int]]):
    cfg = CONFIG[name]
    stop = cfg['JMAX']*k+45
    q = coefficient_polynomials(k,stop,name)
    mod2 = [sum((value&1)<<i for i,value in enumerate(poly)) for poly in q]
    exact_gcds = 0
    zero_alternatives = 0
    nonconstant = []
    for n in range(cfg['prefix']*k+1,stop+1):
        if digit(n,k,name) == 0:
            check_zero_alternative(q,n,k,name)
            zero_alternatives += 1
            continue
        # A geometric predecessor cannot vanish for 0<a<1.
        f0 = q[n-5]
        if f0 and all(value == (-1)**i for i,value in enumerate(f0)):
            continue
        g = gf2_gcd(mod2[n-5],mod2[n-k])
        if g and g.bit_length()-1 <= 2:
            continue
        exact_gcds += 1
        f = sp.Poly.from_list(list(reversed(q[n-5])),A,domain=sp.ZZ)
        h = sp.Poly.from_list(list(reversed(q[n-k])),A,domain=sp.ZZ)
        common = sp.gcd(f,h)
        if common.is_zero:
            raise AssertionError(('unhandled structural return',k,name,n))
        if common.degree() > 0:
            nonconstant.append([n,str(common.as_expr())])
        for factor,multiplicity in sp.factor_list(common)[1]:
            if abs(factor.LC()) == 1 and factor.degree() >= 3:
                # Exact Sturm/root-counting arithmetic, not floating-point isolation.
                count = factor.count_roots(0,sp.Rational(cfg['amax'].numerator,
                                                        cfg['amax'].denominator))
                if count:
                    raise AssertionError(('admissible common factor',k,name,n,str(factor)))
    candidates = sorted(set(j*k+s for j,s in witness_types))
    negative_intervals = exact_negative_cover(q,candidates,cfg['amax'])
    return {'k':k,'name':name,'success':True,'exact_gcds':exact_gcds,
            'pruned_zero_alternatives':zero_alternatives,
            'nonconstant_gcds':nonconstant,'negative_intervals':negative_intervals}


def eval_poly(poly, a: F) -> F:
    out = F(0)
    for c in reversed(poly): out = out*a+c
    return out


def independent_checks() -> dict[str,int]:
    """Independent rational recurrence vs class formula and all tail bounds sampled.
    These tests supplement, not replace, the uniform inequalities.
    """
    count = 0
    tail_count = 0
    for name,cfg in CONFIG.items():
        for k in [26,31,101,102,103,104,139]:
            for a in [F(1,10),F(6,25),cfg['amax']]:
                stop = cfg['JMAX']*k+45
                q = []
                for n in range(stop+1):
                    q.append(F(digit(n,k,name))
                             -(a*q[n-5] if n>=5 else 0)
                             -(q[n-k] if n>=k else 0))
                maxL = stop//5
                powers = [(-a)**i for i in range(maxL+1)]
                T = []
                for p in range(stop//k+1):
                    row=[];total=F(0)
                    for L in range(maxL+1):
                        total += comb(p+L,p)*powers[L]
                        row.append(total)
                    T.append(row)
                indices = {0,5,10,cfg['prefix']*k,stop}
                for j in range(cfg['JMAX']+1):
                    for off in [0,1,5,10,19,k-1,95,99]:
                        n=j*k+off
                        if 0 <= n <= stop: indices.add(n)
                for n in sorted(indices):
                    value=F(0)
                    for p in range(n//k+1):
                        for u,v,sign in PROFILES[name]:
                            rem=n-(p+u)*k-5*v
                            if rem>=0 and rem%5==0:
                                value += sign*(-1)**p*T[p][rem//5]
                    assert value == q[n],(name,k,a,n)
                    count += 1
                    if k >= K:
                        j,s=divmod(n,k)
                        if j > cfg['JMAX']:continue
                        ss=s if s<5*M else 5*M+(s-5*M)%5
                        numerator,tails=rational_type(name,j,ss,k%5)
                        approx=eval_poly(numerator,a)/(1+a)**(cfg['JMAX']+1)
                        error=sum((F(comb(p+L+1,p))*a**(L+1) for p,L in tails),F(0))
                        assert abs(q[n]-approx)<=error,(name,k,a,n)
                        tail_count += 1
    return {'class_formula_checks':count,'tail_enclosure_checks':tail_count}


def packet_checks() -> dict[str,Any]:
    # Uniform all-h early-seed-2 witness. See the elementary proof in the note.
    early_error=F(1,2**26)+F(29+435,2**27)+F(1330+7315,2**17)
    early_gap=F(23,243)
    assert early_error < early_gap
    rho=sp.Rational(6,25)
    U=2*A**9+17*A**8+64*A**7+139*A**6+190*A**5+166*A**4+88*A**3+22*A**2-2*A-3
    S=(12936*A**14+110677*A**13+415612*A**12+894080*A**11
       +1202646*A**10+1029699*A**9+537973*A**8+145064*A**7
       +5657*A**6-4879*A**5-126*A**4-56*A**2-7*A-7)
    low=A*U/(1+A)**9
    high=-A*S/(1+A)**9
    derivative_low=sp.Poly(sp.cancel(sp.diff(low/A,A)*(1+A)**10),A)
    assert all(c>0 for c in derivative_low.all_coeffs())
    derivative_high=sp.cancel(sp.diff(-high,A)*(1+A)**10)
    shifted=sp.Poly(sp.expand(derivative_high.subs(A,A+rho)),A)
    assert all(c>0 for c in shifted.all_coeffs())
    bounds={}
    for m,a in [(1,F(6,25)),(6,F(1,2))]:
        error=F(0)
        for p in range(9):
            r=(13-p)%5
            alpha=(13-p-r)//5
            L=alpha*26+m-int(r==4)
            error += F(comb(p+L+1,p))*a**(L+(1 if m==6 else 0))
        gap=-low.subs(A,rho)/rho if m==1 else -high.subs(A,rho)
        assert sp.Rational(error.numerator,error.denominator)<gap
        bounds[str(m)]={'error':str(error),'gap':str(gap)}
    return {'early_seed2_error':str(early_error),'early_seed2_gap':str(early_gap),
            'paired_witness_bounds':bounds,'shifted_high_derivative_coefficients':
            [str(c) for c in shifted.all_coeffs()]}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,
                        default=Path(__file__).with_name('spacing5_certificate_results.json'))
    args=parser.parse_args()
    uniform={name:uniform_certificate(name) for name in CONFIG}
    print('Uniform certificates:',{name:[len(cells) for cells in data['intervals'].values()]
                                   for name,data in uniform.items()},flush=True)
    bounded={}
    for name in CONFIG:
        witness_types=sorted({tuple(cell[3]) for cell in uniform[name]['intervals']['1']})
        bounded[name]=[bounded_certificate(k,name,witness_types)
                       for k in range(26,101) if k%5]
        print(name,'bounded cases',len(bounded[name]),'all passed',flush=True)
    independent=independent_checks()
    packets=packet_checks()
    result={'status':'All implemented certificates passed; full spacing-five conjecture NOT proved.',
            'script_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
            'sympy_version':sp.__version__,'uniform':uniform,'bounded':bounded,
            'independent_checks':independent,'packet_checks':packets,
            'bounded_case_count':sum(map(len,bounded.values())),
            'exact_gcd_count':sum(d['exact_gcds'] for cases in bounded.values() for d in cases)}
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(independent,'exact gcds',result['exact_gcd_count'],flush=True)
    print('Wrote',args.output,flush=True)

if __name__=='__main__':
    main()
