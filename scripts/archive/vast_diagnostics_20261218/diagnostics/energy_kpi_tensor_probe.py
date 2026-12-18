import ast,json,hashlib
from pathlib import Path
import torch
from typing import Dict
src=Path('/root/uav-ee59-fp32-validation/baselines_clean/unified_e2e_common_v414.py').read_text()
node=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='compute_v395_step_kpis')
ns={'torch':torch,'Dict':Dict};exec(compile(ast.Module(body=[node],type_ignores=[]),'unchanged_source_function','exec'),ns)
f=ns[node.name];torch.manual_seed(44);torch.cuda.set_device(0)
pre=torch.full((100,6),300000.,device='cuda');post=pre-torch.rand_like(pre)*250
pcomp=(torch.rand_like(pre)-.5)*.03125;qcomp=(torch.rand_like(pre)-.5)*.03125
a=dict(pre_battery=pre,post_battery=post,pre_battery_comp=pcomp,post_battery_comp=qcomp,retirement_writeoff=torch.zeros_like(pre),violations=torch.zeros((100,3),dtype=torch.int32,device='cuda'),alive_after=torch.ones((100,6),dtype=torch.bool,device='cuda'))
x=f(**a);y0=f(**{k:v[:50] for k,v in a.items()});y1=f(**{k:v[50:] for k,v in a.items()})
res={k:float((v-torch.cat([y0[k],y1[k]])).abs().max().cpu()) for k,v in x.items()}
out=dict(scope='Identical per-UAV inputs, pure metric function, CUDA batch100 vs50; no Actor/world rollout',source_function_sha256=hashlib.sha256(ast.get_source_segment(src,node).encode()).hexdigest(),max_differences=res)
Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/energy_kpi_tensor_probe.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
