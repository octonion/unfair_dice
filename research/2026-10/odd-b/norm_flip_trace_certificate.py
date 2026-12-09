#!/usr/bin/env python3
"""Exact finite algebra for the norm-flip trace obstruction.

This does NOT prove uniform elimination of every exceptional parameter.
It verifies the Boolean coefficient table and the univariate bounds used to
exclude algebraic degrees <=4 and restrict degree 5 to three quintics.
The derivation of the Boolean constraints from a hypothetical factorization
is a separate mathematical argument in the accompanying response.

Only the Python standard library is used.  All arithmetic is exact.
"""
from fractions import Fraction
from itertools import product
from math import comb
import json


def bernstein_on_half(coefficients):
    """Bernstein coefficients after a=u/2, for 0<=u<=1."""
    degree = len(coefficients)-1
    power = [Fraction(c, 2**j) for j, c in enumerate(coefficients)]
    return [sum((power[j]*Fraction(comb(i,j), comb(degree,j))
                 for j in range(i+1)), Fraction(0))
            for i in range(degree+1)]


def shifted_scaled(coefficients, constant, scale):
    out = [scale*c for c in coefficients]
    out[0] += constant
    return out


def main():
    expected_table = {
        (0,0): {0,1}, (1,0): {-1,0},
        (0,1): {-1,0,1}, (1,1): {0,1,2},
    }
    observed = {pair:set() for pair in expected_table}
    for s1,s2,e,v in product((0,1), repeat=4):
        B=1-s1-s2+2*s1*s2
        observed[(s1,s2)].add(B+s2*e-v)
    assert observed == expected_table

    cubic_bounds=[]
    for s1,s2 in product((0,1),repeat=2):
        # s3=a^3-s1*a^2+s2*a, if the minimal polynomial has degree 3.
        val=[0,s2,-s1,1]
        margins=[min(bernstein_on_half(shifted_scaled(val,1,sign)))
                 for sign in (1,-1)]
        assert all(t>0 for t in margins)
        cubic_bounds.append({'s1':s1,'s2':s2,
                             'margins':[str(t) for t in margins]})

    quartic_bounds=[]
    for (s1,s2),options in expected_table.items():
        for s3 in sorted(options):
            # s4=-a^4+s1*a^3-s2*a^2+s3*a in degree 4.
            val=[0,s3,-s2,s1,-1]
            margins=[min(bernstein_on_half(shifted_scaled(val,1,sign)))
                     for sign in (1,-1)]
            assert all(t>0 for t in margins)
            quartic_bounds.append({'s1':s1,'s2':s2,'s3':s3,
                                   'margins':[str(t) for t in margins]})

    candidates=set(); states=0
    lower=[]; upper=[]
    for s1,s2,e,v,f,g,w in product((0,1),repeat=7):
        if e>f or f*g:
            continue
        states+=1
        B=1-s1-s2+2*s1*s2
        s3=B+s2*e-v
        s4=1-s1*B+(2*s1-1)*s3+s2*f-s1*s2*e+s3*g-w
        # s5=a^5-s1*a^4+s2*a^3-s3*a^2+s4*a in degree 5.
        val=[0,s4,-s3,s2,-s1,1]
        lb=min(bernstein_on_half(shifted_scaled(val,1,1)))
        ub=min(bernstein_on_half(shifted_scaled(val,2,-1)))
        assert lb>0 and ub>0  # -1 < s5 < 2
        lower.append(lb);upper.append(ub)
        less_than_one=min(bernstein_on_half(shifted_scaled(val,1,-1)))
        if less_than_one<=0:
            candidates.add((s1,s2,s3,s4))
    expected={(0,1,0,2),(0,1,-1,2),(0,1,-1,3)}
    assert candidates==expected
    report={
        'status':'all finite identities and inequalities passed',
        'scope':'degrees <=4 excluded; degree 5 restricted, not eliminated',
        'degree_3_bounds':cubic_bounds,
        'degree_4_bounds':quartic_bounds,
        'degree_5_boolean_states':states,
        'degree_5_lower_margin':str(min(lower)),
        'degree_5_upper_margin':str(min(upper)),
        'degree_5_candidates':[
            't^5 + t^3 + 2t - 1',
            't^5 + t^3 + t^2 + 2t - 1',
            't^5 + t^3 + t^2 + 3t - 1',
        ],
    }
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
