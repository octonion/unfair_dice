# Exact supplementary computation for the universal small-parameter argument.
# This program is NOT a proof for all real a in (0,1). It checks signs as a -> 0+.
# The uniform mathematical proof does not rely on this enumeration.
# Run with Python 3; no third-party packages are required.

"""Exact checks of infinitesimal-a branches. No root approximations or numeric sampling."""
from math import gcd
from collections import Counter

def trim(v):
    while v and v[-1] == 0: v.pop()
    return tuple(v)
def next_s(U,n,b,k):
    p=U[n-b] if n>=b else (); q=U[n-k] if n>=k else ()
    out=[0]*max(len(p)+bool(p),len(q))
    for i,v in enumerate(p): out[i+1]+=v
    for i,v in enumerate(q): out[i]+=v
    return trim(out)
def minus_from_one(p):
    out=[-v for v in p] or [0]
    out[0]+=1
    return trim(out)
def germ_sign(p):
    return next((1 if v>0 else -1 for v in p if v),0)
def run(b,k,max_nodes=2_000_000):
    assert 0<b<k and gcd(b,k)==1
    D=6*(b+1)*k; M=(b-1)*(b+k)
    stack=[[(1,)]]; deaths=Counter(); nodes=0; survivors=0
    while stack:
        U=stack.pop()
        while len(U)<=D:
            n=len(U);nodes+=1
            if nodes>max_nodes:return {'b':b,'k':k,'status':'node cap','nodes':nodes,'deaths':sum(deaths.values())}
            s=next_s(U,n,b,k)
            assert germ_sign(s)>=0
            if not s:
                # Both choices are retained exactly.
                stack.append(U+[(1,)])
                if n>=M: raise AssertionError(('structural zero past M',b,k,n,M))
                U.append(())
            else:
                q=minus_from_one(s)
                if germ_sign(q)<0:
                    deaths[n]+=1;break
                if not q and n>=M: raise AssertionError(('zero past M',b,k,n,M))
                U.append(q)
        else:survivors+=1
    return {'b':b,'k':k,'status':'all germs die' if not survivors else 'surviving germs',
            'nodes':nodes,'dead_branches':sum(deaths.values()),'max_death':max(deaths,default=0),
            'survivors':survivors,'theorem_depth':D}
if __name__=='__main__':
    for b,k in [(1,5),(2,5),(3,5),(3,13),(5,7),(5,11),(5,21),(7,9),(7,15),(9,19)]:
        print(run(b,k),flush=True)
