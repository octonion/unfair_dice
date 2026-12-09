"""Exploratory exact necessary-constraint propagation; not an exhaustive solver."""
import sympy as s
from pathlib import Path
from functools import lru_cache
x=s.symbols('x')

@lru_cache(None)
def sign(f):
    f=s.cancel(f)
    if f==0: return 0
    n,d=s.fraction(f)
    def ps(g):
        p=s.Poly(g,x); deg=p.degree()
        if deg<0:return 0
        for N in [deg,deg+4,deg+12]:
            v=[sum(p.nth(i)*s.binomial(k,i)/s.binomial(N,i) for i in range(min(k,deg)+1)) for k in range(N+1)]
            if all(a>=0 for a in v):return 1
            if all(a<=0 for a in v):return -1
        return None
    a,b=ps(n),ps(d)
    return None if a is None or b is None else a*b

def prefixes(h):
    states=[([1],[1])]
    for k in range(1,h):
        ns=[]
        for a,b in states:
            r=1-sum(a[i]*b[k-i] for i in range(1,k))
            if r==0:ns.append((a+[0],b+[0]))
            if r==1:
                ns.append((a+[1],b+[0]))
                if k!=1:ns.append((a+[0],b+[1]))
        states=ns
    return [(a,b) for a,b in states if sum(a[i]*b[h-i] for i in range(1,h))==0]

def run(h,a,b,K,verbose=False):
    vals={};log=[]
    def setval(key,v,why):
        v=s.cancel(v)
        if key in vals:
            if s.cancel(vals[key]-v)!=0: raise AssertionError(('additional equation required',key,vals[key],v,why))
            return False
        if sign(v)==-1 or sign(v-1)==1:raise ValueError(('range',key,v,why))
        vals[key]=v;log.append((key,str(v),why));return True
    for i in range(h):
        for z,v in zip('abuv',[a[i],b[i],a[i],b[i]]):setval((z,i),v,'prefix')
    for z,v in zip('abuv',[0,0,x,1-x]):setval((z,h),v,'split')
    if h==1:
        # The depth-two split lemma proves a2 or b2 is 1; exchange factors.
        setval(('a',2),s.S(1),'depth-two binary branch, up to factor exchange')
        setval(('b',2),s.S(0),'depth-two binary branch, up to factor exchange')
    cons=[]
    for k in range(K+1):
        cons.append(([(('a',i),('b',k-i)) for i in range(k+1)],0 if k==h else 1,True,f'low{k}'))
        cons.append(([(('u',i),('v',k-i)) for i in range(k+1)],1,True,f'high{k}'))
    for r in range(-K,K+1):
        for A,B in [('a','v'),('b','u')]:
            cons.append(([((A,i),(B,i-r)) for i in range(max(0,r),min(K,K+r)+1)],1,False,f'{A}{B}{r}'))
    try:
      for it in range(100):
        changed=False
        for terms,rhs,eq,name in cons:
            known=s.S(0);linear={};bilin=[]
            for ka,kb in terms:
                va=vals.get(ka);vb=vals.get(kb)
                if va==0 or vb==0:continue
                if va is not None and vb is not None:known+=va*vb
                elif va is not None:linear[kb]=linear.get(kb,0)+va
                elif vb is not None:linear[ka]=linear.get(ka,0)+vb
                else:bilin.append((ka,kb))
            rem=s.cancel(rhs-known)
            sr=sign(rem)
            if sr==-1:raise ValueError(('overshoot',name,str(known)))
            if rem==0:
                for key,c in linear.items():
                    if sign(c)==1: changed |= setval(key,0,name)
            elif eq and len(linear)==1 and not bilin:
                key,c=next(iter(linear.items()))
                if sign(c)==1:changed |= setval(key,rem/c,name)
            elif eq and not linear and not bilin:
                # An equation may fix x to a root rather than be contradictory.
                if sr in [-1,1]:raise ValueError(('nonzero equation',name,str(rem)))
        if not changed:break
      return False,log,vals,None
    except ValueError as e:
      return True,log,vals,str(e)

if __name__=='__main__':
 import argparse,json,time
 ap=argparse.ArgumentParser();ap.add_argument('--maxh',type=int,default=5);args=ap.parse_args()
 out=[]
 for h in range(1,args.maxh+1):
    for a,b in prefixes(h):
      start=time.time(); killed,log,vals,reason=run(h,a,b,3*h+2)
      print(h,[i for i,v in enumerate(a) if v],[i for i,v in enumerate(b) if v],killed,reason,'values',len(vals),'sec',round(time.time()-start,2),flush=True)
      out.append(dict(h=h,a=a,b=b,killed=killed,reason=reason,log=log))
 with (Path(__file__).resolve().parent / 'propagation_results.json').open('w') as f:
  json.dump(out,f,indent=2)
