"""Quantization and VRAM evidence for V196/V197 FP16 replay; no scenario edits.

Synthetic numerical samples do NOT assert trained policy differences.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
from scripts.gpu.v196_cuda_compact_replay import compact_bytes

torch.manual_seed(44)
x=(torch.rand(131072,dtype=torch.float32,device='cpu')*2-1) # synthetic [-1,1]
rows=[]
for name,dtype in [('fp16',torch.float16),('bf16',torch.bfloat16),('fp32',torch.float32)]:
    y=x.to(dtype).float()
    err=(y-x).abs()
    rows.append(dict(mode=name,total=int(x.numel()),changed=int((y!=x).sum()),
                     max_absolute_error=float(err.max()),mean_absolute_error=float(err.mean()),
                     rmse=float(err.square().mean().sqrt())))
wide=torch.tensor([0.1,1e-8,1e-5,65504.,70000.,1_000_000.],dtype=torch.float32)
def json_safe(values):
    return ['Infinity' if math.isinf(v) and v>0 else '-Infinity' if math.isinf(v) else 'NaN' if math.isnan(v) else v for v in values]
wide_roundtrip={name:json_safe(wide.to(dtype).float().tolist()) for name,dtype in
                [('fp16',torch.float16),('bf16',torch.bfloat16),('fp32',torch.float32)]}
E=1024;R=524288;F=65536;A=6;D=553
fp16_bytes=compact_bytes(R,E,D,A,F)
fp32_observation_additional=(R+F+E)*A*D*(4-2)
assert fp16_bytes==3982209024,fp16_bytes
assert rows[0]['changed']>0 and rows[2]['changed']==0
assert wide_roundtrip['fp16'][4]=='Infinity'
data=dict(device='cpu arithmetic (real PyTorch dtypes), Vast topology memory arithmetic',
          synthetic_samples='random FP32 values uniform [-1,1], seed 44; not actual UAV observations',
          rows=rows,wide_roundtrip=dict(input=wide.tolist(),**wide_roundtrip),
          memory_bytes=dict(capacity=R,envs=E,obs_dim=D,agents=A,final_capacity=F,
              v197_fp16_replay=fp16_bytes,fp32_obs_only_replay=fp16_bytes+fp32_observation_additional,
              additional_bytes=fp32_observation_additional,
              fp16_replay_gib=fp16_bytes/2**30,
              fp32_obs_only_replay_gib=(fp16_bytes+fp32_observation_additional)/2**30,
              fp32_plus_v197_5p5GiB_reserve=(fp16_bytes+fp32_observation_additional)/2**30+5.5),
          footnote='BF16 critic autocast is independent from FP16 replay storage. FP32 autocast-off does not recover original observations from FP16 replay.')
root=Path(__file__).resolve().parents[2]
p=root/'reports/v198_claims_precision_audit/quantization_and_memory.json'
p.parent.mkdir(exist_ok=True,parents=True)
p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
print(json.dumps(data,indent=2,allow_nan=False))
