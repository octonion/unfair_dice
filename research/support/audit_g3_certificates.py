"""Independent verification of the saved G3 width certificate.
Reconstruct H_i from the actual filter and binomial expansion, rather than
using the explicit H4,H5 formulas in the generation script.
"""
import json
from pathlib import Path
from fractions import Fraction
from math import comb
import sympy as s
R,y=s.symbols('R y');G=1+y+y*y
P=s.Poly(s.expand((1-y)**2*(G**2-R**2*y*y)**2),y)
cert=json.load(open(Path(__file__).with_name('g3_small_width_certificates.json')))
expected={(k,v,d) for k in range(7,12) for v in range(1,k+1) for d in (3,4)}
assert {(c['k'],c['v'],c['drop_depth']) for c in cert}==expected
assert len(cert)==len(expected)
intervals=0
for c in cert:
 k,v,d=c['k'],c['v'],c['drop_depth'];h=k-2;u=R**(k-3)
 inv=[sum((-1)**j*comb(k+j-1,j)*comb(j,n-j) for j in range((n+1)//2,n+1)) for n in range(6)]
 H=[s.expand(sum(P.nth(j)*inv[n-j] for j in range(n+1))) for n in range(6)]
 assert H[0]==1 and H[1]==-h
 B,C=-H[4],H[5];D=h+v;E=H[2]+h*v+s.Rational(v*(v-1),2)
 pol={'row1':h*u-43,'row2plus':H[2]*u-43,'row2minus':-H[2]*u-43}
 for sg in (1,-1):
  if d==3:
   pol[f'row4_{sg}']=sg*(B-D*R**v)*u-37
   pol[f'row5_{sg}']=sg*(C-E*R**v)*u-37
  else:
   pol[f'row4_{sg}']=(sg*R*(B-R**v)-h)*u-37*R
   pol[f'row5_{sg}']=(sg*R*(C-D*R**v)-H[2])*u-37*R
 assert c['failed']==[]
 ins=sorted((s.Rational(z['a']),s.Rational(z['b']),z['polynomial']) for z in c['intervals'])
 assert ins[0][0]==1 and ins[-1][1]==2
 for j in range(len(ins)-1):assert ins[j][1]==ins[j+1][0]
 for a,b,name in ins:
  assert a<b and name in pol
  coeff=s.Poly(s.expand(pol[name].subs(R,a+(b-a)*y)),y)
  n=coeff.degree()
  for ell in range(n+1):
   beta=sum(coeff.nth(j)*s.Rational(comb(ell,j),comb(n,j)) for j in range(ell+1))
   assert beta>=0,(k,v,d,a,b,name,ell,beta)
  intervals+=1
print('Independent exact verification passed:',len(cert),'cases;',intervals,'covering intervals; H_i reconstructed from filter.')
