#!/usr/bin/env python3
"""Exact checks of correlation identities. These checks are not a proof of unfair dice."""
from fractions import Fraction as F
from random import Random
import json
from pathlib import Path

def conv(a,b):
    out=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):out[i+j]+=x*y
    return out

def cubic(a):return sum(x*x*x for x in a)
def delta21(a,h):
    return sum(a[i]*a[i+h]*(a[i]-a[i+h]) for i in range(len(a)-h))
def triple(a,p,q):
    return sum(a[i]*a[i+p]*a[i+p+q] for i in range(max(0,len(a)-p-q)))
def triple_defect(a,p,q):return triple(a,p,q)-triple(a,q,p)
def rhs_sixfold(a,b):
    d=min(len(a),len(b))-1
    return 3*sum(delta21(a,h)*delta21(b,h) for h in range(1,d+1))+3*sum(triple_defect(a,p,q)*triple_defect(b,p,q) for p in range(1,d) for q in range(1,d-p+1))

def modular_conv(a,b):
    assert len(a)==len(b)
    n=len(a)
    return [sum(a[i]*b[(s-i)%n] for i in range(n)) for s in range(n)]

def main():
    rng=Random(12531)
    for z in range(250):
        a=[F(rng.randrange(5),rng.randrange(1,6)) for _ in range(rng.randrange(2,9))]
        b=[F(rng.randrange(5),rng.randrange(1,6)) for _ in range(rng.randrange(2,9))]
        c=conv(a,b);u=conv(a,b[::-1])
        assert sum(x*x for x in c)==sum(x*x for x in u)
        assert cubic(u)-cubic(c)==rhs_sixfold(a,b),(a,b,cubic(u)-cubic(c),rhs_sixfold(a,b))
    a=[F(1),F(1,2),F(0),F(1)]
    b=[F(1),F(1,2)]+[F(0)]*5+[F(1)]
    c=conv(a,b);u=conv(a,b[::-1])
    assert max(c)==1 and max(u)==F(5,4)
    assert cubic(u)-cubic(c)==F(3,16)
    # Cyclic counterexample to reflection contractivity after discarding integer order.
    # A=1+x^20+(x+x^4+x^7+x^13)/2, B=1+x^3+x^9, modulo x^21-1.
    am=[F(0)]*21;bm=[F(0)]*21
    for i in (0,20):am[i]=1
    for i in (1,4,7,13):am[i]=F(1,2)
    for i in (0,3,9):bm[i]=1
    cm=modular_conv(am,bm)
    br=[bm[(-i)%21] for i in range(21)]
    um=modular_conv(am,br)
    assert all(x in (0,1) for x in cm)
    assert max(um)==F(3,2)
    # First-fractional-split principal minor.
    for alpha in [F(1,7),F(1,3),F(1,2),F(5,7)]:
        t=alpha*(1-alpha)
        # The 2 by 2 block is [[0,-sqrt(t)],[-sqrt(t),1-t]].
        assert -t<0
    result={
      'scope':'Exact identity checks; no full conjecture proof or numerical infeasibility claim.',
      'random_rational_identity_cases':250,
      'cap_only_example':{'A':list(map(str,a)),'B':list(map(str,b)),
                         'C':list(map(str,c)),'U':list(map(str,u)),
                         'max_C':str(max(c)),'max_U':str(max(u)),
                         'cubic_difference':str(cubic(u)-cubic(c))},
      'cyclic_example':{'modulus':21,'A':list(map(str,am)),'B':list(map(str,bm)),
                        'C':list(map(str,cm)),'reflected_convolution':list(map(str,um)),
                        'max_reflected':str(max(um))},
      'checks_passed':True
    }
    path=Path(__file__).with_name('exact_checks.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
