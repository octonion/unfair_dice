"""Independent direct-box exact audit of nine-row and width-four certificates.
Reconstructs cases, G^{-k}, squared absolute values, and box Bernstein matrices.
Does not import the certificate generator or its subdivision routine.
"""
from pathlib import Path
from fractions import Fraction as Q
from itertools import product
from math import comb,lcm
from functools import lru_cache
import json,numpy as np
BASE=Path(__file__).resolve().parent

def tidy(p):return {e:c for e,c in p.items() if c}
def canon(W):return tuple(tuple(sorted(tidy(p).items())) for p in W)
def plus(p,q):
 r=dict(p)
 for e,c in q.items():r[e]=r.get(e,0)+c
 return tidy(r)
def scale(p,c):return tidy({e:c*v for e,v in p.items()})
def shift(p,v):return {e+v:(-1)**v*c for e,c in p.items()}
@lru_cache(None)
def inv(k):
 return tuple(sum((-1)**j*comb(k+j-1,j)*comb(j,n-j) for j in range((n+1)//2,n+1)) for n in range(9))
def cv(U,W,n):return [sumdict(scale(W[j],U[i-j]) for j in range(i+1)) for i in range(n)]
def sumdict(ps):
 out={}
 for p in ps:out=plus(out,p)
 return out
ONE={0:1};ZERO={};NI={-1:-1}
def prevs(k):
 out=[]
 for w in range(1,k+1):
  z={w:(-1)**w}
  out.extend([[ONE,ZERO,ZERO,z,scale(z,-w),scale(z,comb(w,2))],
              [ONE,ZERO,ZERO,NI,z,scale(z,-w)],
              [ONE,ZERO,ZERO,NI,NI,z]])
 for tail in ((NI,NI,NI),(ONE,ZERO,ZERO),(NI,ONE,ZERO),(NI,NI,ONE)):
  out.append([ONE,ZERO,ZERO,*tail])
 return out

def legal(w):return all(sum(w[i:i+3])<=1 for i in range(len(w)-2))
def fromword(w):return [tidy({0:w[i],-1:sum(w[max(0,i-2):i+1])-1}) for i in range(len(w))]
def expected(k,graph=False):
 out=set()
 for d in range(3,9):
  if graph and d!=3:continue
  for bits in product((0,1),repeat=d-1):
   word=(1,)+bits
   if word[-1] or word[-2] or not legal(word):continue
   for v in range(1,k+1):
    if graph and v<3:continue
    for old in prevs(k):
     W=fromword(word)+[shift(p,v) for p in cv(inv(v),old,9-d)]
     out.add(canon(W))
 if not graph:
  for bits in product((0,1),repeat=8):
   word=(1,)+bits
   if legal(word):out.add(canon(fromword(word)))
 return out

def add(p,k,v):
 if v:p[k]=p.get(k,0)+v
 if k in p and p[k]==0:del p[k]
@lru_cache(None)
def cheb(n):
 if n==0:return ((0,1),)
 if n==1:return ((1,1),)
 p={}
 for e,c in cheb(n-1):add(p,e+1,2*c)
 for e,c in cheb(n-2):add(p,e,-c)
 return tuple(p.items())
# Build actual filter P=(1-y)^2((1+y+y^2)^2-R^2 y^2)^2.
def bimul(a,b):
 c={}
 for (i,j),v in a.items():
  for (k,l),w in b.items():add(c,(i+k,j+l),v*w)
 return c
G={(0,0):1,(1,0):1,(2,0):1}
qr=bimul(G,G);add(qr,(2,2),-1)
PP=bimul({(0,0):1,(1,0):-2,(2,0):1},bimul(qr,qr))
@lru_cache(None)
def polys(k,CW):
 W=[dict(x) for x in CW];U=inv(k)
 H=[]
 for n in range(9):
  h={}
  for (i,r),c in PP.items():
   if i<=n:add(h,r,c*U[n-i])
  H.append(h)
 out={}
 for n,b in ((6,2),(7,1),(8,0)):
  f={}
  for j in range(n+1):
   for r,c in H[n-j].items():
    for e,d in W[j].items():add(f,(r,e),c*d)
  sq={}
  # Full ordered pairs, taking real parts, independently of generator's upper triangle.
  for (r,e),c in f.items():
   for (s,g),d in f.items():
    for t,z in cheb(abs(e-g)):add(sq,(2*k+r+s+e+g,t),c*d*z)
  add(sq,(6,0),-1225);add(sq,(3,0),-70*b);add(sq,(0,0),-b*b)
  assert all(r>=0 for r,t in sq)
  out[n]=sq
 return out

@lru_cache(None)
def direct_transform(n,a,b):
 # Multiply all power coefficients by D^n and all Bernstein coefficients by L.
 D=lcm(a.denominator,b.denominator);A=int(a*D);W=int((b-a)*D)
 L=lcm(*(comb(n,j) for j in range(n+1)))
 T=np.zeros((n+1,n+1),dtype=object)
 for ell in range(n+1):
  for i in range(n+1):
   T[ell,i]=sum(comb(i,j)*A**(i-j)*W**j*D**(n-i)*comb(ell,j)*(L//comb(n,j)) for j in range(min(ell,i)+1))
 return T

def check_box(p,a,b,c,d):
 n=max(r for r,t in p);m=max(t for r,t in p)
 M=np.zeros((n+1,m+1),dtype=object)
 for (r,t),v in p.items():M[r,t]=v
 B=direct_transform(n,a,b)@M@direct_transform(m,c,d).T
 assert all(v>=0 for v in B.flat)

def audit(name,graph):
 cs=json.loads((BASE/name).read_text());actual={}
 for case in cs:
  k=case['k'];W=canon([{int(e):c for e,c in p.items()} for p in case['W']])
  assert (k,W) not in actual
  actual[k,W]=case
 for k in ((4,) if graph else (5,6)):
  have={W for kk,W in actual if kk==k}
  assert have==expected(k,graph),(k,len(have),len(expected(k,graph)))
 total=0
 for (k,W),case in actual.items():
  assert case['failed']==[]
  pp=polys(k,W);boxes=[]
  for box in case['boxes']:
   a,b=map(Q,box['R']);c,d=map(Q,box['cos']);row=box['row']
   assert Q(1)<=a<b<=Q(3) and Q(-1)<=c<d<=Q(1)
   check_box(pp[row],a,b,c,d);boxes.append((a,b,c,d));total+=1
  assert sum((b-a)*(d-c) for a,b,c,d in boxes)==4
  for i,(a,b,c,d) in enumerate(boxes):
   for aa,bb,cc,dd in boxes[i+1:]:
    assert min(b,bb)<=max(a,aa) or min(d,dd)<=max(c,cc)
 print(name,':',len(cs),'cases,',total,'direct-box certificates; exact coverage and positivity verified.',flush=True)
audit('g3_nine_row_certificates.json',False)
audit('g3_width4_graph_certificates.json',True)
