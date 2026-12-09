"""Certified exhaustive case analysis for (1 + a x^b + x^k) Q(x) in {0,1}[x], Q >= 0, 0 < a < 1.

Everything is exact: integer polynomials in a, Sturm-based real-root isolation with rational
endpoints (sympy), exact gcds, and exact arithmetic in Q[a]/(m) at isolated algebraic values of a.

State of a branch: polynomials U_0..U_{n-1} (the cofactor coefficients as functions of a) and a set
F of closed rational intervals that CONTAINS every a in (0,1) with U_j(a) >= 0 for all j < n.
With s_n = a U_{n-b} + U_{n-k}:
  s_n == 0 identically      -> q_n in {0,1}: two branches
  otherwise                 -> q_n = 1 - s_n (digit 1), F is cut down by 1 - s_n >= 0;
                               in addition, at each a in F where both terms vanish, digit 0 is
                               possible: such a are roots of a gcd, and are followed exactly.
A branch is dead when F is empty (resp. when s_n > 1 at the algebraic point).
"""
import sys, time
import sympy as sp
from sympy import Poly, Rational as Q
a=sp.symbols('a')
EPS=Q(1,10**12)
ONE=Poly(1,a,domain='QQ'); ZERO=Poly(0,a,domain='QQ'); AP=Poly(a,a,domain='QQ'); ONEMA=Poly(1-a,a,domain='QQ')
def strip(u):
    """remove factors a and (1-a), both positive on (0,1)."""
    while u.eval(0)==0: u=sp.div(u,AP)[0]
    while u.eval(1)==0: u=sp.div(u,ONEMA)[0]
    return u
def update(F,u):
    """outer approximation of F ∩ {u >= 0}; removed points have u < 0 certified."""
    if u.is_zero: return list(F)
    u=strip(u)
    if u.degree()==0: return list(F) if u.eval(0)>0 else []
    sq=u.sqf_part(); new=[]
    def add(l,r):
        if new and new[-1][1]>=l: new[-1]=(new[-1][0],max(new[-1][1],r))
        else: new.append((l,r))
    for lo,hi in F:
        iso=sorted(sq.intervals(eps=EPS,inf=lo,sup=hi,sqf=True)) if lo<hi else []
        if lo==hi:
            if u.eval(lo)>=0: add(lo,hi)
            continue
        cur=lo
        for l,r in iso:
            l=max(l,lo); r=min(r,hi)
            if cur<l and u.eval((cur+l)/2)>0: add(cur,l)
            add(l,r); cur=max(cur,r)
        if cur<hi and u.eval((cur+hi)/2)>0: add(cur,hi)
    return new
class AlgPoint:
    def __init__(self,m,l,r): self.m=m; self.l=l; self.r=r
    def red(self,P): return sp.rem(P,self.m)
    def sign(self,P):
        P=self.red(P)
        if P.is_zero: return 0
        co=P.all_coeffs()
        while True:
            lo=hi=Q(0)
            for c in co:   # interval Horner on [l,r] with 0<l<=r
                lo,hi=lo*self.l if lo>=0 else lo*self.r, hi*self.r if hi>=0 else hi*self.l
                lo+=c; hi+=c
            if lo>0: return 1
            if hi<0: return -1
            if self.l==self.r: return 0
            self.l,self.r=self.m.refine_root(self.l,self.r,eps=(self.r-self.l)/1000)
def alg_branch(pt,V,b,k,cap,stats):
    """a fixed at the algebraic point pt; V = exact values (mod m). Returns list of survivors."""
    stack=[V]; surv=[]
    while stack:
        V=stack.pop()
        while True:
            n=len(V)
            if n>cap: surv.append(('alive',n)); break
            s=pt.red((AP*V[n-b] if n>=b else ZERO)+(V[n-k] if n>=k else ZERO))
            if s.is_zero:
                if n>k and all(v.is_zero for v in V[-(k-1):]): surv.append(('TERMINATES',n)); break
                stack.append(V+[ONE]); V=V+[ZERO]; continue
            if pt.sign(ONE-s)<0: stats['alg_dead_depth']=max(stats['alg_dead_depth'],n); break
            V=V+[pt.red(ONE-s)]
    return surv
def run(b,k,cap_mult=60,verbose=False):
    stats={'generic_dead':0,'max_dead_depth':0,'alg_points':0,'alg_dead_depth':0,'survivors':[]}
    stack=[([ONE],[(Q(0),Q(1))])]
    while stack:
        U,F=stack.pop()
        while True:
            n=len(U)
            if n>cap_mult*k: stats['survivors'].append(('generic alive',n,F)); break
            t1=U[n-b] if n>=b else ZERO; t2=U[n-k] if n>=k else ZERO
            s=AP*t1+t2
            if s.is_zero:
                if n>k and all(v.is_zero for v in U[-(k-1):]): stats['survivors'].append(('generic TERMINATES',n,F)); break
                stack.append((U+[ONE],F)); U=U+[ZERO]; continue
            nz=[strip(t) for t in (t1,t2) if not t.is_zero]  # s is not identically 0, so nz is nonempty
            g=nz[0]
            for t in nz[1:]: g=sp.gcd(g,t)
            if g.degree()>=1:
                for m,_ in g.factor_list()[1]:
                    if m.degree()<1: continue
                    for lo,hi in F:
                        for l,r in (m.intervals(eps=EPS,inf=lo,sup=hi,sqf=True) if lo<hi else ([(lo,lo)] if m.eval(lo)==0 else [])):
                            if not (0<r and l<1): continue
                            pt=AlgPoint(m,max(l,Q(1,10**30)),r); stats['alg_points']+=1
                            V=[pt.red(u) for u in U]
                            if any(pt.sign(v)<0 for v in V): continue      # not actually feasible
                            stats['survivors']+=[('algebraic',n,float(l))+x for x in alg_branch(pt,V+[ZERO],b,k,n+cap_mult*k,stats)]
            u=ONE-s
            F=update(F,u)
            if not F:
                stats['generic_dead']+=1; stats['max_dead_depth']=max(stats['max_dead_depth'],n); break
            U=U+[u]
    return stats
if __name__=="__main__":
    b=int(sys.argv[1])
    for k in map(int,sys.argv[2:]):
        t=time.time(); st=run(b,k)
        verdict="PROVED (every branch dies)" if not st['survivors'] else "NOT PROVED: "+str(st['survivors'][:3])
        print(f"b={b} k={k}: {verdict}; branches={st['generic_dead']}, deepest death n={st['max_dead_depth']}, isolated algebraic a examined={st['alg_points']} (deepest death n={st['alg_dead_depth']}) [{time.time()-t:.0f}s]",flush=True)
