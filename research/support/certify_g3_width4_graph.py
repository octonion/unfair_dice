"""Exact exclusion of every G3 width-four/depth-three strip preceded by width≥3."""
from certify_g3_nine_rows import certify,canonical
from g3_nine_row_cases import cases
from pathlib import Path
import json,time
if __name__=='__main__':
 t0=time.monotonic();out=[];unique={}
 selected=[(W,desc) for W,desc in cases(4) if desc[0]==3 and desc[1]>=3]
 for W,desc in selected:unique.setdefault(canonical(W),(W,[]))[1].append(desc)
 for i,(W,descs) in enumerate(unique.values()):
  acc,fail,visited=certify(4,W)
  out.append({'k':4,'W':[{str(e):c for e,c in p.items() if c} for p in W],'descriptions':descs,'boxes':acc,'failed':fail})
  print(i,'boxes',len(acc),'failed',len(fail),'visited',visited,flush=True)
 Path(__file__).with_name('g3_width4_graph_certificates.json').write_text(json.dumps(out,indent=2))
 print('FINISHED','selected',len(selected),'unique',len(out),'failed',sum(bool(c['failed']) for c in out),'seconds',time.monotonic()-t0,flush=True)
