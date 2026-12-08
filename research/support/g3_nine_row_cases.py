"""Exact case enumeration for the nine-row G3 recurrence."""
from math import comb
from itertools import product
def upow(v,N=9):
 return [sum((-1)**(n-3*t)*comb(v,n-3*t)*comb(v+t-1,t) for t in range(n//3+1) if n-3*t<=v) for n in range(N)]
def padd(p,q):
 r=p.copy()
 for e,c in q.items():r[e]=r.get(e,0)+c
 return {e:c for e,c in r.items() if c}
def pscale(p,c):return {e:c*v for e,v in p.items() if c*v}
def pmul(p,q):
 r={}
 for i,a in p.items():
  for j,b in q.items():r[i+j]=r.get(i+j,0)+a*b
 return {e:c for e,c in r.items() if c}
zero={};one={0:1};negInv={-1:-1}
def conv(U,W,N):
 return [sumdict([pscale(W[j],U[i-j]) for j in range(i+1)]) for i in range(N)]
def sumdict(ps):
 r={}
 for p in ps:r=padd(r,p)
 return r
def prev_Ws(k):
 out=[]
 for w in range(1,k+1):
  z={w:(-1)**w}
  out += [([one,zero,zero,z,pscale(z,-w),pscale(z,w*(w-1)//2)],(3,w)),
          ([one,zero,zero,negInv,z,pscale(z,-w)],(4,w)),
          ([one,zero,zero,negInv,negInv,z],(5,w))]
 out += [([one,zero,zero,*abc],(6+i,0)) for i,abc in enumerate([(negInv,negInv,negInv),(one,zero,zero),(negInv,one,zero),(negInv,negInv,one)])]
 return out
def words(d):
 for bits in product([0,1],repeat=d-1):
  w=(1,)+bits
  if w[-1] or w[-2]:continue
  if any(sum(w[i:i+3])>1 for i in range(d-2)):continue
  yield w
def newvals(w,N):
 return [{0:w[i],-1:sum(w[max(0,i-2):i+1])-1} for i in range(min(len(w),N))]
def cases(k):
 out=[]
 for v in range(1,k+1):
  z={v:(-1)**v};U=upow(v)
  for d in [3,4,5]:
   for PW,desc in prev_Ws(k):
    old=[pmul(z,p) for p in conv(U,PW,9-d)]
    W=newvals((1,)+(0,)*(d-1),9)+old
    out.append((W,(d,v,desc)))
  for d in [6,7,8]:
   old=[{v:(-1)**v*U[i]} for i in range(9-d)]
   for word in words(d):
    out.append((newvals(word,9)+old,(d,v,word)))
 for bits in product([0,1],repeat=8):
  w=(1,)+bits
  if any(sum(w[i:i+3])>1 for i in range(7)):continue
  out.append((newvals(w,9),(9,0,w)))
 return out
