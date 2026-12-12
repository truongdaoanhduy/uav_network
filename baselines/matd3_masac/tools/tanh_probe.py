"""Measured CPU distinction between sat99 and zero numerical tanh derivative."""
import json
import math
from pathlib import Path
import sys
import torch

out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
rows=[]
for dtype in (torch.float32,torch.float64):
 z=torch.tensor([0.,1.,math.atanh(.95),math.atanh(.99),math.atanh(.995),3.,5.,8.,9.,10.,20.],
                dtype=dtype,requires_grad=True)
 a=z.tanh();grad=torch.autograd.grad(a.sum(),z)[0]
 for zi,ai,gi in zip(z.detach(),a.detach(),grad):
  rows.append(dict(dtype=str(dtype),z=float(zi),action=float(ai),derivative=float(gi),
                   sat99=bool(abs(ai)>.99),exact_endpoint=bool(abs(ai)==1)))
x=torch.full((128,),math.atanh(.995),requires_grad=True)
y=x.tanh();g=torch.autograd.grad(y.sum(),x)[0]
assert (y.abs()>.99).all() and (g>0).all()
report=dict(torch=torch.__version__,device='cpu',rows=rows,
 counterexample=dict(sat99_pct=100.,zero_gradient_pct=0.,derivative=float(g[0])),
 scope='float64 comparison is a numerical probe only; learner forward/backward is float32')
(out/'TANH_NUMERICAL_PROBE.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
