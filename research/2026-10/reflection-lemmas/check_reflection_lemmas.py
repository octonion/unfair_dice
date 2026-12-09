"""Exact sanity checks for deductions from Monthly Problem 12531.
The mathematical proofs, rather than these finite tests, establish the lemmas.
"""
from fractions import Fraction as F
from math import comb
from random import Random
import json
from pathlib import Path


def conv(a, b):
    c = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i+j] += x*y
    return c


def defect(a):
    return [x-y for x,y in zip(a, reversed(a))]


def order(a):
    return next((i for i,x in enumerate(a) if x), None)


def min_order(a,b):
    vals=[x for x in (a,b) if x is not None]
    return min(vals) if vals else None


def coeff(a,i):
    return a[i] if 0<=i<len(a) else F(0)


def check(a,b):
    c=conv(a,b)
    if max(c)>1:
        return False
    ar,br=a[::-1],b[::-1]
    for i in range(1,max(len(a),len(b))):
        x,y,u,v=coeff(a,i),coeff(b,i),coeff(ar,i),coeff(br,i)
        assert x*v==0 and u*y==0
        assert (x+y-u-v)**2 == (x-u)**2+(y-v)**2+2*x*y+2*u*v
    assert order(defect(c)) == min_order(order(defect(a)),order(defect(b)))
    return True

rng=Random(12531)
alphabet=[F(0),F(0),F(0),F(0),F(1,4),F(1,2),F(3,4),F(1)]
accepted=0
for _ in range(20000):
    m,n=rng.randrange(1,10),rng.randrange(1,14)
    a=[F(1)]+[rng.choice(alphabet) for _ in range(m-1)]+[F(1)]
    b=[F(1)]+[rng.choice(alphabet) for _ in range(n-1)]+[F(1)]
    accepted+=check(a,b)

for L in range(1,31):
    t=[F(comb(2*j,j),4**j) for j in range(L+1)]
    m,n=3*L+1,6*L+2
    a=t+[F(0)]*(m-L-1)+[F(1)]
    b=t+[F(0)]*(n-L-1)+[F(1)]
    c=conv(a,b)
    assert check(a,b)
    assert all(x==1 for x in c[:L+1])
    assert c[-1]==1 and all(x==0 for x in c[-L-1:-1])
    assert a[1]==b[1]==F(1,2)
    assert c[m+1]==F(1,2)

out={"random_seed":12531,"random_pairs_tested":20000,
     "capped_pairs_checked":accepted,"prefix_examples_checked":30,
     "arithmetic":"exact rational",
     "checks":["two endpoint exclusions","four-corner identity", 
               "exact reciprocity-order identity", 
               "arbitrarily long Boolean outer-prefix example (L=1,...,30)"],
     "status":"pass", "limitation":"Finite sanity checks; general claims are established by proofs."}
p=Path(__file__).with_name('reflection_checks.json')
p.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
