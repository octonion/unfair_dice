import pickle,ctypes,time,json
from pathlib import Path
import numpy as np
from scipy import sparse
t0=time.monotonic()
with open('p4_quotient_setup.pkl','rb') as f:Aeq,beq,Aineq,bineq,obj,blocks,monomials=pickle.load(f)
dim=len(obj);target=1.05
eq=sparse.vstack([Aeq,sparse.csr_matrix(-obj.reshape(1,-1))],format='csr');eb=np.r_[beq,target]
lin=sparse.vstack([Aineq,-sparse.eye(dim),sparse.eye(dim)],format='csr');lb=np.r_[bineq,np.zeros(dim),np.ones(dim)]
psds=[];sizes=[]
for BM,sz,label in blocks:
    ids=[r*sz+c for c in range(sz) for r in range(c,sz)]
    scales=[1. if r==c else 2.**.5 for c in range(sz) for r in range(c,sz)]
    psds.append(-sparse.diags(scales)@BM[ids,:]);sizes.append(sz)
A=sparse.vstack([eq,lin]+psds,format='csc');rhs=np.r_[eb,lb,np.zeros(sum(z.shape[0] for z in psds))]
cc=np.zeros(dim);ap=A.indptr.astype(np.int64);ai=A.indices.astype(np.int64);ax=A.data.copy()
ks=np.asarray(sizes,dtype=np.int64);out=np.zeros(dim);diagnostics=np.zeros(5)
lib=ctypes.CDLL(str(Path('scs_bridge.so').resolve()))
ptd=ctypes.POINTER(ctypes.c_double);pti=ctypes.POINTER(ctypes.c_longlong)
lib.run_sdp.argtypes=[ctypes.c_longlong,ctypes.c_longlong,pti,pti,ptd,ptd,ptd,ctypes.c_longlong,ctypes.c_longlong,ctypes.c_longlong,pti,ptd,ptd,ctypes.c_longlong,ctypes.c_double]
def ptr(x):return x.ctypes.data_as(pti if x.dtype==np.int64 else ptd)
print('Direct SCS',A.shape,A.nnz,'PSD',len(sizes),'buildseconds',time.monotonic()-t0,flush=True)
status=lib.run_sdp(A.shape[0],dim,ptr(ap),ptr(ai),ptr(ax),ptr(rhs),ptr(cc),eq.shape[0],lin.shape[0],len(sizes),ptr(ks),ptr(out),ptr(diagnostics),25000,600000.)
np.savez('p4_quotient_scs_iterate.npz',x=out)
eqerr=float(np.max(np.abs(Aeq@out-beq)));ineqerr=float(max(0,np.max(Aineq@out-bineq)))
mineig=min(float(np.linalg.eigvalsh(np.asarray(BM@out).reshape(sz,sz))[0]) for BM,sz,_ in blocks)
result={'seconds':time.monotonic()-t0,'status':status,'diagnostics':diagnostics.tolist(),'overlap':float(-obj@out),'equality_error':eqerr,'inequality_error':ineqerr,'minimum_eigenvalue':mineig,'warning':'Numerical experiment only; no exact certificate'}

with open('p4_quotient_map.pkl','rb') as f:T,free=pickle.load(f)
full=np.asarray(T@out).ravel()
np.savez('p4_quotient_scs_full_iterate.npz',x=full)
with open('p4_setup.pkl','rb') as f:ae,be,ai,bi,oo,bb,mm=pickle.load(f)
result['original_equality_error']=float(np.max(np.abs(ae@full-be)))
result['original_inequality_error']=float(max(0,np.max(ai@full-bi)))
result['original_minimum_eigenvalue']=min(float(np.linalg.eigvalsh(np.asarray(bm@full).reshape(sz,sz))[0]) for bm,sz,_ in bb)
Path('p4_quotient_scs_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
