"""Isolate real Neighbor82 initialization and first CUDA launches with timestamps."""
import argparse, faulthandler, json, sys, time
from pathlib import Path
import torch
import warp as wp
if '--forward-only' in sys.argv:
    wp.config.enable_backward = False
if '--cpu-generic' in sys.argv:
    # Warp documents an empty flag string as its portable CPU configuration.
    wp.config.cpu_compiler_flags = ''
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter, configure_strict_fp32, sample_uniform_warmup_actions)
configure_strict_fp32()
torch.manual_seed(44)
parser = argparse.ArgumentParser()
parser.add_argument('--optimization-level', type=int, choices=(0, 1, 2, 3))
parser.add_argument('--max-unroll', type=int)
parser.add_argument('--device', default='cuda:0')
parser.add_argument('--cache-dir')
parser.add_argument('--compile-mode', choices=('debug', 'release'))
parser.add_argument('--forward-only', action='store_true')
parser.add_argument('--cpu-generic', action='store_true')
parser.add_argument('--cuda-output', choices=('ptx', 'cubin'))
parser.add_argument('--experimental-cpu-no-avx', action='store_true')
parser.add_argument('--out', type=Path)
args = parser.parse_args()
if args.experimental_cpu_no_avx:
    if args.device != 'cpu' or not args.cache_dir:
        parser.error('CPU target guard requires --device cpu and a dedicated --cache-dir')
    from experimental_cpu_target_guard import install_cpu_target_guard
    install_cpu_target_guard()
faulthandler.dump_traceback_later(30, repeat=True)
start = time.perf_counter()
if args.cache_dir:
    wp.config.kernel_cache_dir = args.cache_dir
wp.init()
from zhang_xue.gpu.kernels.mission_v79_reset_obs import step_v67_masked
options = {}
if args.optimization_level is not None:
    options['optimization_level'] = args.optimization_level
if args.max_unroll is not None:
    options['max_unroll'] = args.max_unroll
if args.compile_mode is not None:
    options['mode'] = args.compile_mode
if args.cuda_output is not None:
    options['cuda_output'] = args.cuda_output
if options:
    # Direct module.options mutation leaves cached resolved options/hash stale.
    wp.set_module_options(options, module=step_v67_masked.module)
print('EXPERIMENT_OPTIONS', json.dumps(options), flush=True)
print('RUNTIME', json.dumps({'world_device': args.device, 'warp': wp.__version__,
      'warp_path': wp.__file__, 'cpu_compiler_flags': wp.config.cpu_compiler_flags,
      'cache_dir': wp.config.kernel_cache_dir}), flush=True)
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
          "output_path": str(args[2]) if len(args)>2 else kwargs.get('output_path'),
          "elapsed_s": time.perf_counter()-start, "build_kwargs": kwargs}, default=str), flush=True)
    t = time.perf_counter()
    result = original_build(*args, **kwargs)
    print("CUDA_BUILD_END", json.dumps({"source": source, "seconds": time.perf_counter()-t}), flush=True)
    return result
build.build_cuda = traced_build
env = WarpOneHopZeroSyncAdapter(2, device=args.device, seed=44, horizon=32)
print("WORLD_INITIALIZED", time.perf_counter()-start, flush=True)
obs = env.reset(seed=44)
records = {'world_device': args.device, 'cpu_no_avx': args.experimental_cpu_no_avx,
           'initial_obs': obs.cpu().tolist(), 'steps': []}
from baselines_clean.matd3_benchmarl_fp32 import Neighbor82ActionAdapter
adapter = Neighbor82ActionAdapter(cont_dim=4, disc_dim=8, power_cap_w=.1, p_max_w=.1)
for step in range(8):
    cont, disc = sample_uniform_warmup_actions(obs, adapter, 8)
    obs, reward, terminated, truncated, done, info = env.step(cont, disc)
    if str(args.device).startswith('cuda'):
        torch.cuda.synchronize()
        assert obs.is_cuda and reward.is_cuda
    assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
    records['steps'].append({'cont': cont.cpu().tolist(), 'disc': disc.cpu().tolist(),
        'obs': obs.cpu().tolist(), 'reward': reward.cpu().tolist(),
        'terminated': terminated.cpu().tolist(), 'truncated': truncated.cpu().tolist()})
    print("REAL_WORLD_STEP", args.device, step, reward.cpu().tolist(), flush=True)
faulthandler.cancel_dump_traceback_later()
if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2, allow_nan=False) + '\n')
print("REAL_NEIGHBOR82_WORLD_PASS", json.dumps({"seconds": time.perf_counter()-start,
      "steps": 8, "envs": 2, "obs_dim": env.obs_dim,
      "world_device": args.device,
      "gpu": torch.cuda.get_device_name(args.device) if str(args.device).startswith('cuda') else None}), flush=True)

