"""Numerical facial reduction experiment; not a proof or certificate."""
import pickle, time
import numpy as np
from scipy import sparse
from scipy.linalg import qr
from scipy.sparse.linalg import lsqr
from fractions import Fraction as Q
from pathlib import Path

t0=time.monotonic()
with open('p4_setup.pkl','rb') as f:Aeq,beq,Aineq,bineq,obj,blocks,monomials=pickle.load(f)
# Exact sparse row echelon basis of the homogeneous coefficient identities.
pivots={}
for row in range(1,Aeq.shape[0]):
    rr=Aeq.getrow(row)
    d={int(j):Q(int(round(v))) for j,v in zip(rr.indices,rr.data) if v}
    while d:
        j=max(d)
        if j not in pivots:
            v=d[j];pivots[j]={k:z/v for k,z in d.items()};break
        v=d[j]
        for k,z in pivots[j].items():
            w=d.get(k,Q(0))-v*z
            if w:d[k]=w
            elif k in d:del d[k]
    if row%200==0:print('row',row,'rank',len(pivots),'seconds',time.monotonic()-t0,flush=True)

def reduce_row(rr):
    d={int(j):Q(int(round(v))) for j,v in zip(rr.indices,rr.data) if v}
    while True:
        active=[j for j in d if j in pivots]
        if not active:break
        j=max(active);v=d[j]
        for k,z in pivots[j].items():
            w=d.get(k,Q(0))-v*z
            if w:d[k]=w
            elif k in d:del d[k]
    return d

def mat(rows):
    ri=[];ci=[];vv=[]
    for i,row in enumerate(rows):
        for j,v in row.items():ri.append(i);ci.append(j);vv.append(float(v))
    return sparse.coo_matrix((vv,(ri,ci)),shape=(len(rows),len(obj))).tocsr()
# Quotient basis removes identities from cone entries. Keep original variables
# and equalities; only redundant cone coordinates/inequalities are discarded.
seen={};zero=0
for i in range(Aineq.shape[0]):
    d=reduce_row(Aineq.getrow(i))
    if not d:zero+=1;continue
    scale=abs(next(iter(d.values())));d={j:v/scale for j,v in d.items()}
    seen[tuple(sorted(d.items()))]=d
    if i%10000==0:print('ineq',i,len(seen),'seconds',time.monotonic()-t0,flush=True)
newineq=mat(list(seen.values()))
rng=np.random.default_rng(53)
newblocks=[]
for count,(BM,sz,label) in enumerate(blocks):
    rows=[reduce_row(BM.getrow(i)) for i in range(sz*sz)]
    RM=mat(rows)
    # Select columns spanning the range at a generic sample. Any missed
    # structural relation is checked exactly using rational kernel vectors.
    M=np.asarray(RM@rng.normal(size=len(obj))).reshape(sz,sz)
    _,rt,per=qr(M,pivoting=True)
    rank=int(np.sum(np.abs(np.diag(rt))>1e-8))
    keep=sorted(per[:rank].tolist())
    drop=sorted(set(range(sz))-set(keep))
    valid=True
    if keep and drop:
        K=M[np.ix_(keep,keep)]
        for j in drop:
            co=np.linalg.solve(K,M[keep,j])
            exact=[Q(float(v)).limit_denominator(10000) for v in co]
            for i in range(sz):
                d=dict(rows[i*sz+j])
                for c,k in zip(exact,keep):
                    for z,v in rows[i*sz+k].items():
                        val=d.get(z,Q(0))-c*v
                        if val:d[z]=val
                        elif z in d:del d[z]
                if d:valid=False;break
            if not valid:break
    if not valid:keep=list(range(sz));rank=sz
    if rank:
        ids=[i*sz+j for i in keep for j in keep]
        newblocks.append((RM[ids,:],rank,label))
    if count%100==0:print('block',count,'size',sz,'rank',rank,'exact',valid,'seconds',time.monotonic()-t0,flush=True)
with open('p4_reduced_setup.pkl','wb') as f:pickle.dump((Aeq,beq,newineq,np.zeros(newineq.shape[0]),obj,newblocks,monomials),f)
print('DONE',len(pivots),Aineq.shape,newineq.shape,[(s,t) for (_,s,t) in newblocks[:3]],'cone coordinates',sum(sz*(sz+1)//2 for _,sz,_ in newblocks),'seconds',time.monotonic()-t0,flush=True)
free=[j for j in range(len(obj)) if j not in pivots]
T=mat([reduce_row(sparse.eye(len(obj),format='csr').getrow(j)) for j in range(len(obj))])[:,free]
objred=np.asarray(mat([reduce_row(sparse.csr_matrix(obj.reshape(1,-1)))])[:,free].toarray()).ravel()
eqred=sparse.csr_matrix(([1.],([0],[free.index(0)])),shape=(1,len(free)))
ineqred=sparse.vstack([newineq[:,free],-T,T],format='csr')
bred=np.r_[np.zeros(newineq.shape[0]+len(obj)),np.ones(len(obj))]
blocksred=[(BM[:,free],sz,label) for BM,sz,label in newblocks]
with open('p4_quotient_setup.pkl','wb') as f:pickle.dump((eqred,np.ones(1),ineqred,bred,objred,blocksred,[monomials[j] for j in free]),f)
with open('p4_quotient_map.pkl','wb') as f:pickle.dump((T,free),f)
print('QUOTIENT',len(free),T.nnz,flush=True)
