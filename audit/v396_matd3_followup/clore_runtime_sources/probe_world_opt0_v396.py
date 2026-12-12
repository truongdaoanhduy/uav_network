"""Isolate real Neighbor82 initialization and first CUDA launches with timestamps."""
import faulthandler, json, time
from pathlib import Path
import torch
import warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter, configure_strict_fp32, sample_uniform_warmup_actions)
configure_strict_fp32()
faulthandler.dump_traceback_later(30, repeat=True)
start = time.perf_counter()
wp.init()
seen = set()
original = wp.launch
def traced_launch(kernel, *args, **kwargs):
    name = kernel.module.name
    if name not in seen:
        seen.add(name)
        print("FIRST_KERNEL", json.dumps({"elapsed_s": time.perf_counter()-start,
              "module": name, "kernel": kernel.key, "options": kernel.module.options}, default=str), flush=True)
    return original(kernel, *args, **kwargs)
wp.launch = traced_launch
from warp._src import build
original_build = build.build_cuda
def traced_build(*args, **kwargs):
    source = str(args[0] if args else kwargs.get("cu_path", ""))
    p = Path(source)
    print("CUDA_BUILD_START", json.dumps({"source": source,
          "bytes": p.stat().st_size if p.is_file() else None,
          "elapsed_s": time.perf_counter()-start}), flush=True)
    t = time.perf_counter()
    result = original_build(*args, **kwargs)
    print("CUDA_BUILD_END", json.dumps({"source": source, "seconds": time.perf_counter()-t}), flush=True)
    return result
build.build_cuda = traced_build
from zhang_xue.gpu.kernels.mission_v79_reset_obs import step_v67_masked
step_v67_masked.module.options["optimization_level"] = 0
print("ISOLATED_EXPERIMENT", "masked MAC optimization_level=0 (max_unroll unchanged)", flush=True)
env = WarpOneHopZeroSyncAdapter(2, device="cuda:0", seed=44, horizon=32)
print("WORLD_INITIALIZED", time.perf_counter()-start, flush=True)
obs = env.reset(seed=44)
for step in range(8):
    cont, disc = sample_uniform_warmup_actions(obs, 4, 8)
    obs, reward, terminated, truncated, done, info = env.step(cont, disc)
    torch.cuda.synchronize()
    assert obs.is_cuda and reward.is_cuda and torch.isfinite(obs).all() and torch.isfinite(reward).all()
    print("REAL_CUDA_STEP", step, reward.cpu().tolist(), flush=True)
faulthandler.cancel_dump_traceback_later()
print("REAL_NEIGHBOR82_CUDA_WORLD_PASS", json.dumps({"seconds": time.perf_counter()-start,
      "steps": 8, "envs": 2, "obs_dim": env.obs_dim, "gpu": torch.cuda.get_device_name()}), flush=True)

