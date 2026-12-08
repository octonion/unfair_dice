"""Exploratory SDP outer approximation; numerical results are not certificates."""
import sys, time, json
from pathlib import Path
from itertools import combinations_with_replacement
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
sys.path.insert(0, str(Path(__file__).parent.parent/'moments'))
from verify_square_positive import add, multiply, degree

t0=time.monotonic()
m,n,level=7,13,4
names=[('a',i) for i in range(1,m)]+[('b',j) for j in range(1,n) if j not in {m,n-m}]
index={v:i for i,v in enumerate(names)}; nv=len(names); one={():1}
def coefficient(f,i,top):
    return one if i in (0,top) else {(index[f,i],):1} if (f,i) in index else {}
a=[coefficient('a',i,m) for i in range(m+1)]
b=[coefficient('b',i,n) for i in range(n+1)]
c=[]
for k in range(m+n+1):
    p={}
    for i in range(max(0,k-n),min(m,k)+1): p=add(p,multiply(a[i],b[k-i]))
    c.append(p)
forbidden=[z for k in (m,n) for z in c[k] if z]
def valid(z):
    return not any(all(z.count(i)>=f.count(i) for i in set(f)) for f in forbidden)
monomials=[z for d in range(5) for z in combinations_with_replacement(range(nv),d) if valid(z)]
idx={z:i for i,z in enumerate(monomials)}; dim=len(idx)
def reduce(p): return {idx[z]:v for z,v in p.items() if z in idx and v}
eqs={}; pos={}
def insert(dst,p):
    q=reduce(p)
    if q: dst[tuple(sorted(q.items()))]=q
generators=[]
for k in range(1,m+n):
    if k in (m,n): generators.extend({z:1} for z in c[k] if z)
    else: generators.append(add(multiply(c[k],c[k]),c[k],-1))
for ai in range(m+1):
    for bj in range(n+1):
        w=multiply(a[ai],b[bj])
        if w: generators.append(multiply(w,add(one,c[ai+bj],-1)))
for p in generators:
    if p:
        for z in monomials:
            if len(z)>4-degree(p): break
            insert(eqs,multiply(p,{z:1}))
literals=[{(i,):1} for i in range(nv)]+[{():1,(i,):-1} for i in range(nv)]
small=[one]
for d in range(1,5):
    for ids in combinations_with_replacement(range(2*nv),d):
        p=one
        for i in ids:p=multiply(p,literals[i])
        insert(pos,p)
        if d<=2:small.append(p)
for ck in c[1:-1]:
    if ck:
        p=add(one,ck,-1)
        for q in small:
            if degree(p)+degree(q)<=4:insert(pos,multiply(p,q))
def mat(rows):
    ri=[];ci=[];vv=[]
    for i,row in enumerate(rows):
        for j,v in row.items():ri.append(i);ci.append(j);vv.append(v)
    return sparse.coo_matrix((vv,(ri,ci)),shape=(len(rows),dim)).tocsr()
Aeq=sparse.vstack([mat([{idx[()]:1}]),mat(list(eqs.values()))],format='csr')
beq=np.r_[1.,np.zeros(len(eqs))]
Aineq=-mat(list(pos.values()));bineq=np.zeros(len(pos))
obj=np.zeros(dim)
for i in range(m+1):
    for j,v in reduce(multiply(a[i],b[i])).items():obj[j]-=v
print('built',dim,len(eqs),len(pos),'elapsed',round(time.monotonic()-t0,2),flush=True)
basis1=[()]+[(i,) for i in range(nv)]
basis2=[z for z in monomials if len(z)<=2]
blocks=[];seen=set()
def block(w,basis,label):
    key=tuple(sorted(reduce(w).items()))
    if not key or key in seen:return
    seen.add(key)
    rows=[]
    for z in basis:
        for v in basis: rows.append(reduce(multiply(w,{tuple(sorted(z+v)):1})))
    blocks.append((mat(rows),len(basis),label))
block(one,basis2,'bare')
for wi,w in enumerate(small[1:]):block(w,basis1,'box'+str(wi))
for k,ck in enumerate(c[1:-1],1):block(add(one,ck,-1),basis1,'cap'+str(k))
print('blocks',len(blocks),flush=True)
if '--export' in sys.argv:
    import pickle
    with open('p4_setup.pkl','wb') as f:pickle.dump((Aeq,beq,Aineq,bineq,obj,blocks,monomials),f)
    raise SystemExit(0)
log=[]
for iteration in range(70):
    res=linprog(obj,A_ub=Aineq,b_ub=bineq,A_eq=Aeq,b_eq=beq,bounds=(0,1),method='highs-ipm',options={'time_limit':180})
    if not res.success:
        print('LP stop',res.message,flush=True);break
    x=res.x; cuts=[]; worst=0.;bad=0
    for BM,sz,label in blocks:
        vals,vecs=np.linalg.eigh(np.asarray(BM@x).reshape(sz,sz))
        worst=min(worst,float(vals[0]))
        for ev in np.flatnonzero(vals < -2e-7)[:2]:
            v=vecs[:,ev];row=np.asarray(np.outer(v,v).ravel()@BM).ravel()
            scale=max(np.linalg.norm(row),1e-15);row/=scale
            cuts.append((float(vals[ev])/scale,row,label));bad+=1
    value=-float(res.fun)
    entry={'iteration':iteration,'overlap_upper':value,'worst_eigenvalue':worst,'negative_directions':bad,'seconds':time.monotonic()-t0}
    log.append(entry);print(json.dumps(entry),flush=True)
    Path('p4_experiment_progress.json').write_text(json.dumps(log,indent=2))
    np.savez('p4_experiment_iterate.npz',x=x)
    if value<1+1e-7 or not cuts:break
    cuts.sort(key=lambda z:z[0]);cuts=cuts[:500]
    Aineq=sparse.vstack([Aineq,-sparse.csr_matrix(np.vstack([r for _,r,_ in cuts]))],format='csr')
    bineq=np.r_[bineq,np.zeros(len(cuts))]
    if time.monotonic()-t0>1800:break
print('done numerical exploration only',flush=True)
