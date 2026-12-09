"""Checks for the b=3 note: (1) closed forms vs. the recurrence, (2) Sturm certification of the limit inequalities, (3) Steps A and B on the exact polynomials for 13<=k<=60."""

print('--- (1) closed forms ---')
import sympy as sp
a=sp.symbols('a')
def main_branch(k,N):
    # digits: class 0 ->1; class k mod 3 ->1 for n>=k; class 2k mod 3 ->1 for n>=2k+3 ; else 0
    q=[]
    for n in range(N+1):
        s=(a*q[n-3] if n>=3 else 0)+(q[n-k] if n>=k else 0)
        r=n%3
        if r==0: c=1
        elif r==k%3: c=1 if n>=k else 0
        else: c=1 if n>=2*k+3 else 0
        q.append(sp.expand(c-s))
    return q
def e(j): return sum((-a)**l for l in range(j+1))
def S(i): return sum((l+1)*(-a)**l for l in range(i))
def T(j): return sum(sp.binomial(l+2,2)*(-a)**l for l in range(j+1))
def closed(k):
    tau=lambda i: 0 if i==0 else sp.expand(e(i-1)-a*T(i-1))
    om=[e(k)]; pi=[a*S(k)]; ka=[tau(k)]
    for i in range(1,7): om.append(sp.expand(1-a*om[-1]-tau(i)))
    for i in range(1,7): pi.append(sp.expand(1-a*pi[-1]-om[i]))
    for i in range(1,7): ka.append(sp.expand(1-a*ka[-1]-pi[i]))
    return om,pi,ka
for k in (7,8,10,11,13,14,20):
    q=main_branch(k,5*k+18); om,pi,ka=closed(k); ok=True
    for i in range(0,7):
        ok&= sp.expand(q[3*k+3*i]-om[i])==0 and sp.expand(q[4*k+3*i]-pi[i])==0 and sp.expand(q[5*k+3*i]-ka[i])==0
    for i in range(0,k+1):
        ok&= sp.expand(q[3*i]-e(i))==0 and sp.expand(q[k+3*i]-a*S(i))==0
        if i>=1: ok&= sp.expand(q[2*k+3*i]-(e(i-1)-a*T(i-1)))==0
    ok&= sp.expand(ka[1]-a*(a*S(k)+a*e(k-1)-(e(k-1)-a*T(k-1))))==0
    print("k=%d closed forms match recurrence: %s"%(k,ok))
print('--- (2) limit inequalities ---')
import sympy as sp
a=sp.symbols('a'); Q=sp.Rational
E=1/(1+a); R=a/(1+a)**2; L2=(1+a+a**2)/(1+a)**3
def e(j): return sum((-a)**l for l in range(j+1))
def T(j): return sum(sp.binomial(l+2,2)*(-a)**l for l in range(j+1))
tau=lambda i: sp.expand(e(i-1)-a*T(i-1))
om=[E]; pi=[R]; ka=[L2]
for i in range(1,5): om.append(1-a*om[-1]-tau(i))
for i in range(1,5): pi.append(1-a*pi[-1]-om[i])
for i in range(1,5): ka.append(1-a*ka[-1]-pi[i])
def certify(name,f,lo,hi,sign):
    """prove sign*f>0 on [lo,hi]: numerator has no root there (denominator (1+a)^m>0) and right sign at lo."""
    num,den=sp.fraction(sp.together(f)); P=sp.Poly(sp.expand(num),a)
    assert sp.Poly(den,a).count_roots(lo,hi)==0 and den.subs(a,lo)>0
    nr=P.count_roots(lo,hi); v=sp.nsimplify(f.subs(a,lo))
    ok=(nr==0) and (sign*v>0)
    print(f"{name}: roots of numerator in [{lo},{hi}] = {nr}; value at {lo} = {float(v):+.6f}  -> {'CERTIFIED' if ok else 'FAILED'}")
    return ok
lo,hi=Q(46,100),Q(1,2)
ok=True
ok&=certify("pi_2 - 0.4 > 0",pi[2]-Q(4,10),lo,hi,+1)
ok&=certify("pi_3 - 0.09 > 0",pi[3]-Q(9,100),lo,hi,+1)
ok&=certify("pi_4 - 0.8 > 0",pi[4]-Q(8,10),lo,hi,+1)
ok&=certify("kappa_4 + 0.06 < 0",ka[4]+Q(6,100),lo,hi,-1)
k1=sp.together(ka[1]); print("kappa_1 limit =",sp.factor(k1))
main=(a*(1+a)**2-1)/(1+a)**3
print("main(0.46) =",float(main.subs(a,lo)), " tail bound at k=13:",float(lo**13*(1+lo*15+lo*14*15/2)))
print("d/da main numerator:",sp.factor(sp.together(sp.diff(main,a))))
print("ALL CERTIFIED" if ok else "PROBLEM")
print('--- (3) exact Steps A, B ---')
import sympy as sp, sys
from sympy import Poly, Rational as Q
a=sp.symbols('a')
def e(j): return sum((-a)**l for l in range(j+1))
def S(i): return sum((l+1)*(-a)**l for l in range(i))
def T(j): return sum(sp.binomial(l+2,2)*(-a)**l for l in range(j+1))
def chain(k):
    tau=lambda i: sp.expand(e(i-1)-a*T(i-1))
    om=[e(k)]; pi=[a*S(k)]; ka=[tau(k)]
    for i in range(1,5): om.append(sp.expand(1-a*om[-1]-tau(i)))
    for i in range(1,5): pi.append(sp.expand(1-a*pi[-1]-om[i]))
    for i in range(1,5): ka.append(sp.expand(1-a*ka[-1]-pi[i]))
    return om,pi,ka
def definite(f,lo,hi,sign,openlo=False):
    P=Poly(sp.expand(f),a,domain='QQ')
    pt=(lo+hi)/2
    return P.count_roots(lo,hi)==(1 if (openlo and P.eval(lo)==0) else 0) and sign*P.eval(pt)>0
bad=[]
for k in range(13,61):
    if k%3==0: continue
    om,pi,ka=chain(k)
    okA=definite(sp.cancel(ka[1]/a),Q(0),Q(46,100),-1)
    okB=all(definite(pi[i],Q(46,100),Q(1,2),+1) for i in (2,3,4)) and definite(ka[4],Q(46,100),Q(1,2),-1)
    if not (okA and okB): bad.append(k)
print("k=13..60 (3 does not divide k): kappa_1<0 on (0,0.46], pi_2,pi_3,pi_4>0 and kappa_4<0 on [0.46,0.5] verified exactly; failures:",bad)
# deviation formula sanity check
k=13; om,pi,ka=chain(k); t=Q(47,100)
E=1/(1+a); R=a/(1+a)**2; L2=(1+a+a**2)/(1+a)**3
xe=(e(k)-E).subs(a,t); xr=(a*S(k)-R).subs(a,t); xt=((e(k-1)-a*T(k-1))-L2).subs(a,t)
tau=lambda i: sp.expand(e(i-1)-a*T(i-1))
omL=[E]; piL=[R]; kaL=[L2]
for i in range(1,5): omL.append(1-a*omL[-1]-tau(i))
for i in range(1,5): piL.append(1-a*piL[-1]-omL[i])
for i in range(1,5): kaL.append(1-a*kaL[-1]-piL[i])
lhs=sp.nsimplify(ka[4].subs(a,t)-kaL[4].subs(a,t)); rhs=t**4*(xt-4*xr+10*xe)
print("deviation identity for kappa_4 (k=13, a=0.47):",sp.simplify(lhs-rhs)==0, float(lhs))
print('--- (4) explicit certificates for k = 7, 8, 10, 11 (polynomials of Lemma 5) ---')
def chainN(k,n):
    tau=lambda i: sp.expand(e(i-1)-a*T(i-1))
    om=[e(k)]; pi=[a*S(k)]; ka=[tau(k)]
    for i in range(1,n+1): om.append(sp.expand(1-a*om[-1]-tau(i)))
    for i in range(1,n+1): pi.append(sp.expand(1-a*pi[-1]-om[i]))
    for i in range(1,n+1): ka.append(sp.expand(1-a*ka[-1]-pi[i]))
    return om,pi,ka
def sgn(f,lo,hi,sign,strip_a=False):
    f=sp.cancel(f/a) if strip_a else f
    P=Poly(sp.expand(f),a,domain='QQ')
    return P.count_roots(lo,hi)==0 and sign*P.eval((lo+hi)/2)>0
H=Q(1,2); res={}
om,pi,ka=chainN(8,1);  res[8]=sgn(ka[1],Q(0),H,-1,True)
om,pi,ka=chainN(10,4); res[10]=sgn(ka[1],Q(0),Q(478,1000),-1,True) and sgn(om[4],Q(478,1000),H,-1)
om,pi,ka=chainN(11,4); c=Q(455,1000)
res[11]=sgn(ka[1],Q(0),c,-1,True) and all(sgn(pi[i],c,H,+1) for i in (2,3,4)) and sgn(ka[4],c,H,-1)
om,pi,ka=chainN(7,6); c1,c2=Q(43,100),Q(45,100)
res[7]=(sgn(ka[1],Q(0),c1,-1,True) and all(sgn(pi[i],c1,H,+1) for i in (2,3,4)) and sgn(ka[4],c2,H,-1)
        and all(sgn(pi[i],c1,c2,+1) for i in (5,6)) and sgn(ka[6],c1,c2,-1))
print("certificates:",res, "ALL OK" if all(res.values()) else "PROBLEM")
print('--- (5) numerical sanity check of Lemma 2 on a grid ---')
from fractions import Fraction as Fr
from math import comb
ok=True
for num in range(1,51):
    x=Fr(num,100)
    ej=Fr(0); Si=Fr(0); Tj=Fr(0)
    for j in range(0,40):
        ej+=(-x)**j; Tj+=comb(j+2,2)*(-x)**j
        ok&= (1-x<=ej<=1) and abs(ej-1/(1+x))<=x**(j+1)
        ok&= Tj<=1 and abs(Tj-1/(1+x)**3)<=comb(j+3,2)*x**(j+1)
        Si+=(j+1)*(-x)**j; i=j+1          # S_i with i=j+1 terms
        ok&= Si<=1 and abs(Si-1/(1+x)**2)<=(i+1)*x**i and (Si>0 or (i==2 and x==Fr(1,2)))
        if i>=1: ok&= (ej - 0) >= 0
        tau_i=ej-x*Tj                      # tau_{j+1}
        ok&= tau_i>0
print("Lemma 2 and tau_i>0 hold at a=0.01..0.50, indices up to 40:",ok)
