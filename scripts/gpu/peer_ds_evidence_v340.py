#!/usr/bin/env python3
"""V340: controlled DATA peer dissemination, idempotent DS and data-mule.

Inherits source MAC/PHY/DSDV kernels (no synthetic packet transfers), retains
HELLO110 decoded peer data and per-UAV HELLO power. Application action=2 is
GCS/PEER *compact* routing with decentralized DSDV heuristic, not a learned
8-way per-UAV recipient head. The two-phase counterfactual mutes only UAV0's
application sends, not its forwarding or radio, so GCS-origin0 data must be
carried by another UAV when data mule is enabled.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch
import warp as wp

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]

from scripts.gpu.hello_data_experiment_v338 import make_world_params
from scripts.gpu.hello_telemetry_world_v339 import HelloTelemetryWorldV339
from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80


class HelloPeerEvidenceWorldV340(HelloTelemetryWorldV339):
    # Same HELLO-power step as V339, with peer dissemination explicitly opted in.

    def __init__(self,params):
        if not params.obs_schema_v2 or not params.hello_power_control_v337:
            raise ValueError('V340 requires decoded HELLO telemetry + learned HELLO power')
        if not params.enable_peer:
            raise ValueError('Peer dissemination must be enabled')
        if not params.decentralized_peer_select:
            raise ValueError('V340 requires decentralized peer selection (no position oracle)')
        if params.routing_profile not in ('dsdv','neighbor82') or abs(params.tx_power_w-.1)>1e-8:
            raise ValueError('V340 requires mode-2 packet MAC (DSDV/Neighbor82) and 100mW reference power')
        # V339 constructor intentionally rejects peer opt-in; the V340 subclass
        # validates peer policy first and then builds the same V80 base world.
        WarpParallelMissionV80.__init__(self,params)
        if ((not self.network.dims.enable_peer_telemetry and not params.hello90_only_v369)
                or not self.network.dims.decentralized_peer_select):
            raise RuntimeError('Network discovery cannot be bypassed')


def make_peer_world_v340(*,envs:int=2,seed:int=44,data_mule:bool=True,
                         steps:int=24,device:str='cpu'):
    base=make_world_params(envs=envs,steps=steps,seed=seed,device=device)
    params=replace(base,obs_schema_v2=True,enable_peer=True,
        enable_data_mule=bool(data_mule),decentralized_peer_select=True)
    return HelloPeerEvidenceWorldV340(params)


def run_peer_then_mule_v340(*,envs:int=2,seed:int=44,
                           peer_steps:int=6,gcs_steps:int=8,
                           data_mule:bool=True,hello_power_w:float=.1,device:str='cpu'):
    if peer_steps<2 or gcs_steps<1 or peer_steps+gcs_steps>500:
        raise ValueError('Invalid peer+GCS step counts')
    if not np.isfinite(hello_power_w) or not .025<=hello_power_w<=.5:
        raise ValueError('HELLO power must be in [0.025, 0.5] W')
    world=make_peer_world_v340(envs=envs,seed=seed,data_mule=data_mule,
                                  steps=peer_steps+gcs_steps,device=device)
    xy=wp.zeros((envs,6,2),dtype=wp.float32,device=device)
    power=torch.full((envs,6),float(hello_power_w),dtype=torch.float32,device=device)
    for _ in range(peer_steps):
        d=wp.full((envs,6),2,dtype=wp.int32,device=device)
        world.step_hello_power(xy,d,power)
    net=world.network.data
    peer_deliveries=int(net['stats_peer'].numpy().astype(np.int64).sum())
    before=net['ledger_gen'].numpy()
    copied_origin0=int((before[:,1:6,0,:]>=0).sum())
    if peer_deliveries<1 or copied_origin0<1:
        raise RuntimeError('Peer dissemination did not deliver data in control phase')
    if int(net['stats_gcs'].numpy().sum())!=0:
        raise RuntimeError('Peer-only phase unexpectedly delivered DATA to GCS')
    for _ in range(gcs_steps):
        dest=np.ones((envs,6),dtype=np.int32)
        dest[:,0]=0  # CRITICAL: UAV0 application does not send GCS DATA
        world.step_hello_power(xy,wp.array(dest,dtype=wp.int32,device=device),power)
    result=net['ledger_gen'].numpy()
    gcs_org0=int((result[:,6,0,:]>=0).sum())
    peer_seen=net['hello_rx_at_us'].numpy()[:,:6,:6]>=0
    return {
       'profile':'V340_REAL_PEER_DS_MULE_HELLO110_CPU',
       'envs':envs,'seed':seed,'device':device,'peer_steps':peer_steps,'gcs_steps':gcs_steps,
       'peer_data_deliveries':peer_deliveries,
       'other_uavs_holding_origin0_cells':copied_origin0,
       'gcs_origin0_evidence_cells':gcs_org0,
       'gcs_received_packet_count':int(net['stats_gcs'].numpy().astype(np.int64).sum()),
       'app_data_sent_directly_to_gcs_by_origin0':0,
       'hello_power_w':hello_power_w,'data_mule_enabled':bool(data_mule),
       'network_peer_discovery_from_hello':bool(peer_seen.any()),
       'decentralized_DSDV_peer_selection':True,
       'mac_ack_count':int(net['stats_mac_ack'].numpy().astype(np.int64).sum()),
       'network_ack_count':int(net['stats_e2e'].numpy().astype(np.int64).sum()),
       'mac_retries':int(net['stats_retry'].numpy().astype(np.int64).sum()),
       'mac_overflow_count':int(np.count_nonzero(net['overflow'].numpy())),
       'no_8way_learned_recipient':True,
       'rx_idle_energy_accounted':False,
       'caveat':'DS source origin+generation dedup from source Warp implementation; peer selection follows decentralized DSDV route heuristic. No learned recipient yet.',
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    p.add_argument('--envs',type=int,default=2)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--peer-steps',type=int,default=6)
    p.add_argument('--gcs-steps',type=int,default=8)
    p.add_argument('--hello-power-w',type=float,default=.1)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Refusing report overwrite')
    pair={mode:run_peer_then_mule_v340(envs=args.envs,seed=args.seed,
        peer_steps=args.peer_steps,gcs_steps=args.gcs_steps,
        hello_power_w=args.hello_power_w,data_mule=enabled,device=args.device)
        for mode,enabled in (('mule_off',False),('mule_on',True))}
    args.output.write_text(json.dumps(pair,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(pair,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
