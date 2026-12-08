"""Exact bivariate Bernstein exclusion of G3 strip widths 5 and 6.
All arithmetic used for acceptance is integral. This is a research verifier;
a successful output is required before treating any case as proved.
"""
from g3_nine_row_cases import cases,upow
from math import comb,lcm
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
import json,time
from functools import lru_cache

def add(p,key,v):
 if v:p[key]=p.get(key,0)+v
 if key in p and not p[key]:del p[key]

def cheb(n):
 if n==0:return {0:1}
 if n==1:return {1:1}
 a={0:1};b={1:1}
 for _ in range(2,n+1):
  c={}
  for j,v in b.items():add(c,j+1,2*v)
  for j,v in a.items():add(c,j,-v)
  a,b=b,c
 return b

P=[{0:1},{0:2},{0:3,2:-2},{},{4:1,0:-3},{4:-2,2:4,0:-6},{4:1,0:-3},{},{0:3,2:-2}]
def polynomial_set(k,W):
 U=upow(k)
 H=[]
 for n in range(9):
  h={}
  for j in range(n+1):
   for p,c in P[j].items():add(h,p,c*U[n-j])
  H.append(h)
 out=[]
 for n,boundary in [(6,2),(7,1),(8,0)]:
  f={}
  for j in range(n+1):
   for rp,c in H[n-j].items():
    for le,d in W[j].items():add(f,(rp,le),c*d)
  sq={}
  ff=list(f.items())
  for ii,((r,e),c) in enumerate(ff):
   for jj in range(ii,len(ff)):
    (s,g),d=ff[jj]
    fac=c*d*(1 if ii==jj else 2)
    for tp,v in cheb(abs(e-g)).items():add(sq,(2*k+r+s+e+g,tp),fac*v)
  add(sq,(6,0),-1225)
  add(sq,(3,0),-70*boundary)
  add(sq,(0,0),-boundary**2)
  assert min(r for r,t in sq)>=0
  out.append((n,sq))
 return out

@lru_cache(None)
def transforms(n,m):
 # Integer power-basis transformations R=1+2u, t=2v-1.
 T=np.zeros((n+1,n+1),dtype=object);V=np.zeros((m+1,m+1),dtype=object)
 for i in range(n+1):
  for j in range(i+1):T[j,i]=comb(i,j)*2**j
 for i in range(m+1):
  for j in range(i+1):V[j,i]=comb(i,j)*2**j*(-1)**(i-j)
 ln=lcm(*(comb(n,j) for j in range(n+1)));lm=lcm(*(comb(m,j) for j in range(m+1)))
 B=np.zeros((n+1,n+1),dtype=object);C=np.zeros((m+1,m+1),dtype=object)
 for i in range(n+1):
  for j in range(i+1):B[i,j]=comb(i,j)*(ln//comb(n,j))
 for i in range(m+1):
  for j in range(i+1):C[i,j]=comb(i,j)*(lm//comb(m,j))
 return B@T,C@V

def bernstein(p):
 n=max(r for r,t in p);m=max(t for r,t in p)
 a=np.zeros((n+1,m+1),dtype=object)
 for (r,t),v in p.items():a[r,t]=v
 B,C=transforms(n,m)
 return B@a@C.T

@lru_cache(None)
def split_matrices(n):
 L=np.zeros((n+1,n+1),dtype=object);R=np.zeros_like(L)
 for i in range(n+1):
  for j in range(i+1):L[i,j]=comb(i,j)*2**(n-i)
  for j in range(i,n+1):R[i,j]=comb(n-i,j-i)*2**i
 return L,R

def split(A,axis):
 if axis==0:
  L,R=split_matrices(A.shape[0]-1);return L@A,R@A
 L,R=split_matrices(A.shape[1]-1);return A@L.T,A@R.T

def certify(k,W,limit=18):
 ps=polynomial_set(k,W)
 arrays=[bernstein(p) for _,p in ps]
 stack=[(Q(1),Q(3),Q(-1),Q(1),0,arrays)]
 accepts=[];fails=[];visited=0
 while stack:
  a,b,c,d,depth,As=stack.pop();visited+=1
  hit=next((i for i,A in enumerate(As) if all(v>=0 for v in A.flat)),None)
  if hit is not None:
   accepts.append({'R':[str(a),str(b)],'cos':[str(c),str(d)],'row':ps[hit][0]});continue
  if depth>=limit or visited>20000:
   fails.append([str(a),str(b),str(c),str(d)]);continue
  axis=depth%2
  halves=[split(A,axis) for A in As]
  left=[x[0] for x in halves];right=[x[1] for x in halves]
  if axis==0:
   mid=(a+b)/2
   stack.append((mid,b,c,d,depth+1,right));stack.append((a,mid,c,d,depth+1,left))
  else:
   mid=(c+d)/2
   stack.append((a,b,mid,d,depth+1,right));stack.append((a,b,c,mid,depth+1,left))
 return accepts,fails,visited

def canonical(W):return tuple(tuple(sorted((e,c) for e,c in p.items() if c)) for p in W)
if __name__=='__main__':
 t0=time.monotonic();out=[]
 for k in (5,6):
  unique={}
  for W,desc in cases(k):unique.setdefault(canonical(W),(W,[]))[1].append(desc)
  print('START',k,'cases',len(cases(k)),'unique',len(unique),flush=True)
  for i,(W,descs) in enumerate(unique.values()):
   acc,fail,visited=certify(k,W)
   out.append({'k':k,'W':[{str(e):c for e,c in p.items() if c} for p in W],'descriptions':descs,'boxes':acc,'failed':fail})
   print(k,i,'boxes',len(acc),'failed',len(fail),'visited',visited,'seconds',round(time.monotonic()-t0,2),flush=True)
   Path(__file__).with_name('g3_nine_row_certificates.json').write_text(json.dumps(out,indent=2))
 print('FINISHED','cases',len(out),'failed',sum(bool(c['failed']) for c in out),'seconds',time.monotonic()-t0,flush=True)
