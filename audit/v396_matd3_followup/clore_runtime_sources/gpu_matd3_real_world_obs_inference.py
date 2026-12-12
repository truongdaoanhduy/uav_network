"""Strict FP32 CUDA MATD3 actor pass on authentic V395 Neighbor82 CPU world observations."""
from pathlib import Path
import base64,gzip,io,json,torch,numpy as np
from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
dev=torch.device("cuda:0")
obs=np.load(io.BytesIO(gzip.decompress(base64.b64decode(Path("real_neighbor82_cpu_obs16.npy.gz.b64").read_text()))))
assert obs.shape==(16,6,90),obs.shape
torch.manual_seed(44)
cpu=CanonicalMATD3FP32(num_agents=6,obs_dim=90,cont_dim=4,disc_dim=8,power_cap_w=.1,p_min_w=.025,p_max_w=.1,device="cpu")
torch.manual_seed(44)
gpu=CanonicalMATD3FP32(num_agents=6,obs_dim=90,cont_dim=4,disc_dim=8,power_cap_w=.1,p_min_w=.025,p_max_w=.1,device="cuda:0")
with torch.no_grad():
    x=torch.from_numpy(obs).to(dev).float()
    ids=gpu.actor._agent_eye.unsqueeze(0).expand(16,-1,-1)
    z=gpu.actor.mlp(torch.cat([x,ids],dim=-1).reshape(16*6,-1)).reshape(16,6,-1)[...,:4]
    z_cpu=cpu.actor.mlp(torch.cat([torch.from_numpy(obs),cpu.actor._agent_eye.unsqueeze(0).expand(16,-1,-1)],dim=-1).reshape(16*6,-1)).reshape(16,6,-1)[...,:4]
    a=z.tanh();da=1-a.square()
    cont,disc=gpu.act(x,explore=False)
    assert cont.is_cuda and z.is_cuda and all(p.dtype==torch.float32 for p in gpu.parameters())
    diff=(z-z_cpu.to(dev)).abs().max().item()
    data={"schema":"MATD3_V395_CUDA_INFERENCE_GENUINE_NEIGHBOR82_OBS","gpu":torch.cuda.get_device_name(0),
          "torch":torch.__version__,"seed":44,"real_observation_origin":"Warp Neighbor82 CPU reset, E16, H1000, V395",
          "strict_fp32":True,"cuda_actor_outputs":bool(z.is_cuda),"cpu_cuda_pre_tanh_max_abs_diff":diff,
          "obs_max_abs":x.abs().max().item(),"abs_z_max":z.abs().max().item(),
          "abs_z_mean":z.abs().mean().item(),"abs_z_gt2_pct":100*(z.abs()>2).float().mean().item(),
          "abs_z_gt3_pct":100*(z.abs()>3).float().mean().item(),
          "tanh_abs_gt095_pct":100*(a.abs()>.95).float().mean().item(),
          "tanh_abs_gt099_pct":100*(a.abs()>.99).float().mean().item(),
          "mean_tanh_derivative":da.mean().item(),
          "pct_derivative_below_001":100*(da<.01).float().mean().item(),
          "per_action_mean_abs_z":z.abs().mean(dim=(0,1)).tolist(),
          "per_action_fraction_saturated_z_gt3":(100*(z.abs()>3).float().mean(dim=(0,1))).tolist(),
          "peak_cuda_memory_mib":torch.cuda.max_memory_allocated()/2**20,
          "caution":"Actor CUDA pass only, World observations were captured on CPU; not GPU-world training"}
Path("results").mkdir(exist_ok=True)
Path("results/matd3_cuda_actor_real_obs_e16.json").write_text(json.dumps(data,indent=2)+"\n")
print("V395_MATD3_CUDA_ACTOR_ON_REAL_WORLD_OBS_PASS")
print(json.dumps(data,indent=2))
