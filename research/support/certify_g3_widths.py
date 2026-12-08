"""Exact Bernstein interval certificates for G3 widest strip widths 7..11.
No numerical solver is used. Each accepted dyadic interval has nonnegative
Bernstein coefficients for a polynomial that contradicts a necessary bound.
"""
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import json
import sympy as s
R=s.symbols('R')
x=R**2
def coeffs(p):
    p=s.Poly(s.expand(p),R)
    return [Q(p.nth(i)) for i in range(p.degree()+1)]
def bernstein(p,a,b):
    n=len(p)-1
    ap=[Q(1)]
    wp=[Q(1)]
    for _ in range(n):
        ap.append(ap[-1]*a);wp.append(wp[-1]*(b-a))
    c=[sum((p[i]*comb(i,j)*ap[i-j] for i in range(j,n+1)),Q(0))*wp[j] for j in range(n+1)]
    return [sum((c[j]*Q(comb(l,j),comb(n,j)) for j in range(l+1)),Q(0)) for l in range(n+1)]
def polys(k,v,d):
    h=k-2;u=R**(k-3);A=Q((k-2)*(k-3),2)
    H2=A-2*x
    H4=(k**4-14*k**3-24*k*k*x+47*k*k+24*k*x-10*k+24*x*x-72)/24
    H5=-(k**5-20*k**4-40*k**3*x+95*k**3+120*k*k*x-40*k*k+120*k*x*x+160*k*x-516*k+240*x*x-480*x+720)/120
    B=-H4;C=H5;D=h+v;E=H2+h*v+Q(v*(v-1),2)
    out=[("row1",h*u-43),("row2plus",H2*u-43),("row2minus",-H2*u-43)]
    if d==3:
        for sg in [1,-1]:
            out.append((f"row4_{sg}",sg*(B-D*R**v)*u-37))
            out.append((f"row5_{sg}",sg*(C-E*R**v)*u-37))
    elif d==4:
        for sg in [1,-1]:
            out.append((f"row4_{sg}",(sg*R*(B-R**v)-h)*u-37*R))
            out.append((f"row5_{sg}",(sg*R*(C-D*R**v)-H2)*u-37*R))
    return [(name,coeffs(p)) for name,p in out]
def certify(k,v,d,maxdepth=18):
    ps=polys(k,v,d)
    stack=[(Q(1),Q(2),0)]
    accepted=[]
    failed=[]
    while stack:
        a,b,depth=stack.pop()
        found=None
        for name,p in ps:
            bc=bernstein(p,a,b)
            if min(bc)>=0:
                found=name;break
        if found:
            accepted.append({"a":str(a),"b":str(b),"polynomial":found})
        elif depth>=maxdepth:
            failed.append((a,b))
        else:
            mid=(a+b)/2
            stack.append((mid,b,depth+1));stack.append((a,mid,depth+1))
    return {"k":k,"v":v,"drop_depth":d,"intervals":accepted,"failed":[[str(a),str(b)] for a,b in failed]}
allcert=[]
for k in range(7,12):
    for d in [3,4]:
        for v in range(1,k+1):
            res=certify(k,v,d)
            allcert.append(res)
            print(k,d,v,len(res["intervals"]),len(res["failed"]),flush=True)
            if res["failed"]:print(res["failed"][:5],flush=True)
with open(Path(__file__).with_name('g3_small_width_certificates.json'),'w') as f:
    json.dump(allcert,f,indent=2)
print("ALL",len(allcert),"failed",sum(bool(x["failed"]) for x in allcert),flush=True)
