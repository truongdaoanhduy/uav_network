"""Reproducible FP32 tanh derivative check, explanatory only (not a training cure).

Demonstrates an upstream dL/da=1 and the downstream dL/dz=1-tanh(z)^2.
For sufficiently large z in FP32, tanh(z) rounds to exactly +/-1,
so its derivative becomes exactly 0 in the PyTorch autodiff graph.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch


def examine(device:str='cpu'):
    z=torch.tensor([0.,3.,5.,7.,8.,9.,10.,12.,-10.],device=device,dtype=torch.float32,requires_grad=True)
    a=torch.tanh(z)
    a.sum().backward()
    grad=z.grad.detach().cpu()
    act=a.detach().cpu()
    rows=[]
    for logit,action,g in zip(z.detach().cpu().tolist(),act.tolist(),grad.tolist()):
        analytic=1.0-action**2
        rows.append({'logit_z':logit,'action_tanh_z':action,
                     'autograd_dz_when_dL_da_1':g,'one_minus_action_squared':analytic,
                     'autograd_equals_f32_chainrule':abs(g-analytic)<1e-7})
    assert all(r['autograd_equals_f32_chainrule'] for r in rows)
    assert rows[0]['autograd_dz_when_dL_da_1']==1.0
    assert rows[6]['autograd_dz_when_dL_da_1']==0.0
    return {'context':'Scientific FP32 mechanism demonstration, not a claim of training outcome',
            'torch_version':torch.__version__,'dtype':'torch.float32','device':device,
            'upstream_dL_da':1.0,'rows':rows,
            'interpretation':'A saturated tanh can set dL/dz to exactly zero even if dL/da is nonzero. The complete actor parameter gradient may still be nonzero from other samples or parameter paths.'}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--device',default='cpu')
 p.add_argument('--output',type=Path,default=None)
 a=p.parse_args()
 data=examine(a.device)
 if a.output:
  a.output.parent.mkdir(parents=True,exist_ok=True)
  a.output.write_text(json.dumps(data,indent=2)+'\n')
 print(json.dumps(data,indent=2))
if __name__=='__main__':main()
