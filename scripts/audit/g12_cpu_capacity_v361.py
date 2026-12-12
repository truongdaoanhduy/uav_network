#!/usr/bin/env python3
"""G12 partial evidence: ACTUAL 1024-env Warp-CPU hybrid MATD3 capacity.

Never labels G12 CUDA-ready. Refuses resource-unsafe measurements instead of
OOM'ing the host. Benchmarks are not training-convergence or CUDA-parity proofs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import resource
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]


def payload_per_transition_bytes(*,n_agents=6,obs_dim=95,continuous_dim=4,recipient_dim=8):
    # Each transition stores TWO full 6x95 observations plus applied action,
    # one-hot destination, scalar reward and scalar terminated. All float32.
    return 4*(2*n_agents*obs_dim+n_agents*continuous_dim+n_agents*recipient_dim+2)


def replay_payload(capacity):
    if capacity<1:
        raise ValueError('capacity must be positive')
    item=payload_per_transition_bytes()
    return {'capacity':capacity,'payload_bytes_per_transition':item,
            'minimum_fp32_payload_bytes':item*capacity,
            'minimum_fp32_payload_gib':round(item*capacity/2**30,4),
            'excludes':'Python per-transition dictionaries/tensor views, temporary sampling stacks, model/optimizer, simulator and CUDA allocator'}


def pilot_replay_hard_limit():
    from scripts.gpu.train_joint_radio_v345 import run_joint_radio_cpu_v345
    source=inspect.getsource(run_joint_radio_cpu_v345)
    found=re.findall(r'if\s+len\(replay\)\s*>\s*(\d+)\s*:\s*replay\s*=\s*replay\s*\[\s*-\s*\1\s*:\s*\]',source)
    if len(found)!=1:
        raise RuntimeError('Unknown changed replay retention: inspect production runner before making a capacity claim')
    return int(found[0])


def hardware_probe():
    import psutil
    import torch
    import warp as wp
    return {
        'torch_version':torch.__version__,
        'warp_version':getattr(wp,'__version__','unknown'),
        'torch_cuda_available':bool(torch.cuda.is_available()),
        'warp_cuda_available':bool(wp.is_cuda_available()),
        'cuda_device_count':int(torch.cuda.device_count()),
        'system_ram_gib':round(psutil.virtual_memory().total/2**30,3),
        'available_ram_mib_before':round(psutil.virtual_memory().available/2**20,1),
    }


def run_cpu_probe(*,envs,steps,batch_size,updates_per_step,learning_starts,seed=44,
                  min_free_ram_mib=2400):
    from scripts.gpu.train_joint_radio_v345 import run_joint_radio_cpu_v345
    import psutil
    h=hardware_probe()
    if h['available_ram_mib_before']<min_free_ram_mib:
        raise MemoryError(f'Not enough free memory for safe {envs}-env probe: '
                          f"{h['available_ram_mib_before']}MiB < {min_free_ram_mib}MiB")
    t0=time.perf_counter()
    res=run_joint_radio_cpu_v345(envs=envs,steps=steps,seed=seed,
        batch_size=batch_size,updates_per_step=updates_per_step,
        learning_starts=learning_starts,epsilon=.3,
        radio_idle_power_w=.2,radio_rx_power_w=.25)
    elapsed=time.perf_counter()-t0
    assert res['envs']==envs and res['steps']==steps
    if not res['losses_finite'] or res['mac_overflow_worlds']!=0:
        raise RuntimeError('Hybrid MATD3 loss/nonoverflow invariant failed')
    if res['training_updates']==0:
        raise RuntimeError('No actual critic/actor update was exercised')
    if not res['zhang_eq27_28_integrated']:
        raise RuntimeError('Production reward disabled')
    last=res['last_loss']
    if last.get('actor_loss') is not None:
        for k in ('motion_tanh_saturation_fraction',
                  'hello_power_tanh_saturation_fraction',
                  'data_power_tanh_saturation_fraction',
                  'data_power_pre_tanh_abs_mean'):
            if k not in last or not math.isfinite(float(last[k])):
                raise RuntimeError(f'Invalid G11 saturation diagnostic: {k}')
    return {
        'status':'PASS_CPU_SAMPLE',
        'envs':envs,'vector_steps':steps,'transitions_generated':envs*steps,
        'batch_size':batch_size,'updates_per_step':updates_per_step,
        'learning_starts':learning_starts,'seed':seed,
        'actual_optimizer_updates':res['training_updates'],
        'wall_seconds':round(elapsed,4),
        'transitions_per_wall_second_including_training':round(envs*steps/elapsed,3),
        'process_peak_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),
        'process_rss_mib_after':round(psutil.Process().memory_info().rss/2**20,1),
        'actual_hello_packets':res['actual_hello_packets'],
        'gcs_delivered':res['gcs_delivered'],'peer_delivered':res['peer_delivered'],
        'mac_overflow_worlds':res['mac_overflow_worlds'],
        'losses_finite':res['losses_finite'],
        'zhang_eq27_28_integrated':res['zhang_eq27_28_integrated'],
        'last_loss':last,
        'full_20k_training_completed':False,
        'cuda_parity_tested':False,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--envs',type=int,default=1024)
    p.add_argument('--steps',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=2048)
    p.add_argument('--updates-per-step',type=int,default=4)
    p.add_argument('--learning-starts',type=int,default=0)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--min-free-ram-mib',type=int,default=2600)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(f'Refuse to overwrite existing evidence: {a.output}')
    if a.envs<1 or a.steps<1 or a.batch_size<1 or a.updates_per_step<1 or a.min_free_ram_mib<0:
        raise ValueError('Invalid G12 CPU probe parameters')
    meta=hardware_probe()
    cap=pilot_replay_hard_limit()
    report={
        'version':'V361 G12 partial CPU audit',
        'utc':datetime.now(timezone.utc).isoformat(),
        'hardware':meta,
        'pilot_replay_capacity_transitions':cap,
        'pilot_replay_supported_as_full_500k':cap>=500000,
        'target_replay_500k':replay_payload(500_000),
        'target_replay_1m':replay_payload(1_000_000),
        'target_batch_2048':replay_payload(a.batch_size),
        'profile':'real Warp V345/V357 Zhang reward, DSDV PHY/MAC, hybrid CTDE MATD3 on CPU',
        'production_sources_sha256':{
            f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in (
                'scripts/gpu/train_joint_radio_v345.py',
                'scripts/gpu/radio_listen_world_v345.py',
                'uav_network/algorithms/baselines/hybrid_matd3_v344.py',
            )},
        'gpu_parity_status':'BLOCKED_CUDA' if not(meta['torch_cuda_available'] and meta['warp_cuda_available']) else 'NOT_TESTED',
        'full_training_status':'NOT_TESTED',
        'g12_gate_status':'PENDING',
        'limitations':'CPU-only short benchmark; no parity, 500k replay, 20k episodes or real CUDA throughput proof; sample time is not long-horizon throughput',
    }
    try:
        report['cpu']=run_cpu_probe(envs=a.envs,steps=a.steps,
            batch_size=a.batch_size,updates_per_step=a.updates_per_step,
            learning_starts=a.learning_starts,seed=a.seed,min_free_ram_mib=a.min_free_ram_mib)
    except MemoryError as e:
        report['cpu']={'status':'BLOCKED_MEMORY','reason':str(e)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('version','gpu_parity_status','g12_gate_status','pilot_replay_capacity_transitions','pilot_replay_supported_as_full_500k','cpu')},ensure_ascii=False,indent=2))
    if report['cpu']['status']!='PASS_CPU_SAMPLE':
        raise SystemExit(2)


if __name__=='__main__':
    main()
