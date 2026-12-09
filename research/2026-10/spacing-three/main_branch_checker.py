"""Independent checker for 1 + a x^3 + x^k (3 does not divide k, k >= 4).  Pure Python, no CAS.

It trusts only Lemma 5 (1)-(2) of the note (which positions are forced to be 0) and the rules
  s_n = a q_{n-3} + q_{n-k};  s_n > 0  =>  q_n = 1 - s_n;  q_n >= 0.
It follows the single remaining branch with exact integer polynomials m_n(a), keeps a rational
interval I that contains every admissible a, checks with its own Sturm sequences that s_n > 0 on
all of I (so the digit is forced), and cuts I by m_n >= 0.  The case k is proved when I is empty.
"""
import sys
from fractions import Fraction as Fr
def trim(p):
    while p and p[-1]==0: p=p[:-1]
    return p
def add(p,q):
    n=max(len(p),len(q)); return trim([(p[i] if i<len(p) else 0)+(q[i] if i<len(q) else 0) for i in range(n)])
def neg(p): return [-c for c in p]
def shift(p): return [0]+p if p else []
def ev(p,x):
    r=Fr(0)
    for c in reversed(p): r=r*x+c
    return r
def deriv(p): return trim([i*p[i] for i in range(1,len(p))])
def rem(p,q):
    p=[Fr(c) for c in p]; q=[Fr(c) for c in q]
    while len(p)>=len(q) and p:
        f=p[-1]/q[-1]; d=len(p)-len(q)
        for i in range(len(q)): p[i+d]-=f*q[i]
        p=trim(p)
    return p
def divexact(p,q):
    p=[Fr(c) for c in p]; out=[Fr(0)]*(len(p)-len(q)+1)
    while len(p)>=len(q) and p:
        f=p[-1]/Fr(q[-1]); d=len(p)-len(q); out[d]=f
        for i in range(len(q)): p[i+d]-=f*q[i]
        p=trim(p)
    assert not p; return trim(out)
def gcd(p,q):
    while q: p,q=q,rem(p,q)
    return p
def squarefree(p):
    g=gcd(p,deriv(p)); return divexact(p,g) if len(g)>1 else [Fr(c) for c in p]
def sturm(p):
    seq=[p,deriv(p)]
    while seq[-1]:
        r=rem(seq[-2],seq[-1]); seq.append(neg(r))
    return seq[:-1]
def variations(seq,x):
    s=[v for v in (ev(f,x) for f in seq) if v!=0]
    return sum(1 for i in range(len(s)-1) if (s[i]>0)!=(s[i+1]>0))
def strip_ends(p):
    """divide out a^i (1-a)^j : positive on (0,1)"""
    p=trim(list(p))
    while p and p[0]==0: p=p[1:]
    while p and ev(p,Fr(1))==0: p=divexact(p,[1,-1])
    return p
def roots_in(p,lo,hi,eps=Fr(1,10**9)):
    """isolating intervals (l,r], width<eps, of the distinct real roots of p in [lo,hi]; exact roots at lo reported as (lo,lo)."""
    sq=squarefree(p); seq=sturm(sq); out=[]
    if ev(sq,lo)==0: out.append((lo,lo))
    def rec(l,r,vl,vr):
        c=vl-vr
        if c==0: return
        if r-l<eps and c==1: out.append((l,r)); return
        m=(l+r)/2; vm=variations(seq,m)
        rec(l,m,vl,vm); rec(m,r,vm,vr)
    rec(lo,hi,variations(seq,lo),variations(seq,hi))   # counts roots in (lo,hi]
    return sorted(out)
def positive_on(p,I):
    lo,hi=I; p=strip_ends(p)
    if not p: return False
    return not roots_in(p,lo,hi) and ev(p,(lo+hi)/2)>0
def cut(p,I):
    """outer hull of {a in I : p(a) >= 0}; None if empty (p < 0 on all of I)."""
    lo,hi=I; p=strip_ends(p)
    if len(p)==1: return I if p[0]>0 else None
    rts=roots_in(p,lo,hi); pts=[lo]+[x for lr in rts for x in lr]+[hi]; keep=[]
    for (l,r) in rts: keep+= [l,r]
    cur=lo
    for (l,r) in rts+[(hi,hi)]:
        if cur<l and ev(p,(cur+l)/2)>0: keep+=[cur,l]
        cur=max(cur,r)
    return (min(keep),max(keep)) if keep else None
def run(k,verbose=False):
    assert k>=4 and k%3
    m=[]; I=(Fr(0),Fr(1)); log=[]
    for n in range(0,60*k):
        t1=shift(m[n-3]) if n>=3 else []; t2=m[n-k] if n>=k else []
        s=add(t1,t2); r=n%3
        digit = 1 if r==0 else (1 if n>=k else 0) if r==k%3 else (1 if n>=2*k+3 else 0)
        if digit==0:
            assert not s, "structural zero expected"      # Lemma 5 (1),(2)
            m.append([]); continue
        if n>0 and not positive_on(s,I): return ("FAILED: digit not certified forced",n,I,log)
        mn=add([1],neg(s)); m.append(mn)
        if not mn: continue
        J=cut(mn,I)
        if J is None: log.append((n,None)); return ("PROVED",n,I,log)
        if J!=I: log.append((n,J)); I=J
    return ("NOT DECIDED",n,I,log)
if __name__=="__main__":
    for k in map(int,sys.argv[1:]):
        verdict,n,I,log=run(k)
        steps="; ".join(f"n={nn}: a in [{float(J[0]):.5f}, {float(J[1]):.5f}]" if J else f"n={nn}: empty" for nn,J in log)
        print(f"k={k}: {verdict} at n={n}.  Cuts: {steps}",flush=True)
