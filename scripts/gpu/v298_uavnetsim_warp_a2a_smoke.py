#!/usr/bin/env python3
"""Real CUDA mission smoke for V298 A2A+MAC port, NOT whole UavNetSim parity."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'research/zhang_xue/src')]

def main():
    a = argparse.ArgumentParser()
    a.add_argument('--envs',type=int,default=128)
    a.add_argument('--steps',type=int,default=3)
    a.add_argument('--seed',type=int,default=44)
    a.add_argument('--device',default='cuda:0')
    a.add_argument('--output',type=Path,required=True)
    args = a.parse_args()
    if not (1 <= args.envs <= 4096 and 1 <= args.steps <= 100):
        raise ValueError('smoke bounds are 1..4096 envs and 1..100 steps')
    import numpy as np
    import torch
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288
    from zhang_xue.learners.actor_adapter import encode_actor_observation_v277
    from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
    from zhang_xue.gpu.zhang_eq26_footprint_v287 import eq26_footprint_from_world_v287
    from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch

    params = GPUWorldV80Params.from_yaml(
        ROOT / 'research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml',
        envs=args.envs, device=args.device, seed=args.seed,
        zhang_force_action=True, zhang_reward_no_shield=True,
        emit_pooled_observation=False,
        cw_inclusive_upper=0,
        enable_strongest_capture=True,
        scenario_overrides=('w_loc_team=0',
                            'exploration_reward_mode=ds_ignorance',
                            'enable_peer_dissemination=true',
                            'enable_data_mule_forwarding=true'),
    )
    w = WarpParallelMissionV288(params)
    assert w.obstacle_model_id == 4
    assert int(w.network.dims.cw_inclusive_upper) == 0
    assert int(w.network.dims.enable_strongest_capture) == 1

    def observe():
        return encode_actor_observation_v277(
            wp.to_torch(w.buffers['obs']), wp.to_torch(w.buffers['mask']).float(),
            'zhang_eq26_footprint95',
            local_ds=local_ds_from_world_v280(w, learner_device=args.device),
            building_fov=eq26_footprint_from_world_v287(w, learner_device=args.device),
        )

    obs = observe()
    assert obs.shape == (args.envs, 6, 95)
    assert torch.isfinite(obs).all()
    sample_gain_before = w.network.data['gain'].numpy()[0].tolist()
    action_xy = torch.zeros((args.envs,6,2),device=args.device,dtype=torch.float32)
    comm_action_count = 0
    for _ in range(args.steps):
        # SAME non-learned event-driven GCS-first routing choice as V295/V296.
        # Only PHY A2A and CW/capture flags differ; do not silently suppress DATA.
        comm_action = event_driven_comm_action_torch(obs).to(torch.int32)
        comm_action_count += int((comm_action != 0).sum().item())
        w.step(wp.from_torch(action_xy, dtype=wp.float32),
               wp.from_torch(comm_action, dtype=wp.int32))
        w.auto_reset_gpu()
        obs = observe()
        assert torch.isfinite(obs).all(), 'nonfinite 95D actor observation'
    net = w.network
    summary = {
        'status':'V298_REAL_GPU_A2A_MISSION_SMOKE_PASS',
        'source_v296_not_modified':True,
        'a2a_phy_active':params.obstacle_model,
        'obstacle_model_id':w.obstacle_model_id,
        'cw_inclusive_upper':int(net.dims.cw_inclusive_upper),
        'strongest_capture':int(net.dims.enable_strongest_capture),
        'routing_source':'PROJECT_HELLO_PATH_VECTOR_NOT_UPSTREAM_DSDV',
        'packet_source':'PROJECT_PACKED_DS_NOT_UPSTREAM_WIRE_FORMAT',
        'full_uavnetsim_parity':False,
        'gpu_device':args.device,'envs':args.envs,'steps':args.steps,
        'obs_dim':int(obs.shape[-1]),
        'finite_obs':True,
        'comm_policy':'V295_EVENT_DRIVEN_GCS_FIRST',
        'non_silent_comm_actions':comm_action_count,
        'observed_peer_slots_mean':float(obs[...,16:51].reshape(args.envs,6,5,7)[...,4].float().sum(-1).mean().item()),
        'sample_gain_row0':sample_gain_before[0],
        'mac_stats':{k:int(np.asarray(net.data[k].numpy()).ravel().sum())
                    for k in ('stats_gcs','stats_mac_ack','stats_retry','stats_drop','overflow')},
        'safety_gate_pass':False, # smoke does not establish mission safety
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(summary,indent=2)+"\n",encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__ == '__main__':
    main()
