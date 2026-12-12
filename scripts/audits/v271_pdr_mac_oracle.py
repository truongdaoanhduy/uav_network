"""V271 paired end-to-end DATA cohort PDR using actual Warp MAC, 2 PHY modes.

PDR audit tracks unique GCS-destined DATA offers before queuing (not HELLO,
not every attempted hop) and first reception at GCS. Do not pool invalid worlds.
This is truth-aware oracle, not a learned policy. Only use in separate research
processes; production scenario and algorithm modules remain unchanged.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audits.v271_sinr_shadow_multipath_gpu import MODES,attach_shadow_multipath_world


def run_pdr(mode:str,seed:int,envs:int,steps:int,return_home:bool,scenario:str,device:str,output:Path):
    import scripts.audits.v268_oracle_route_gpu as oracle
    import zhang_xue.gpu.mission_v80 as model
    baseline=model.WarpParallelMissionV80
    original_class=attach_shadow_multipath_world(mode,seed)
    instances=[]
    class MeteredWorld(original_class):
        def __init__(self,params):
            super().__init__(params)
            self.network.dims.enable_pdr_audit=1
            instances.append(self)
    try:
        model.WarpParallelMissionV80=MeteredWorld
        result=oracle.run(envs,seed,steps,scenario,device,7.,None,return_home=return_home)
    finally:
        model.WarpParallelMissionV80=baseline
    if len(instances)!=1:raise ValueError('Expected a single metered world')
    world=instances[0]
    n=world.network.data
    offers=n['pdr_gcs_offered'].numpy().astype(np.int64)
    receive=n['pdr_gcs_received'].numpy().astype(np.int64)
    invalid=np.any(n['pdr_invalid'].numpy()>0,axis=1)
    bad=(receive>offers) | invalid
    if np.any(receive>offers):raise ValueError('PDR received exceeds offered count')
    valid=~bad
    pdr=float(receive[valid].sum()/offers[valid].sum()) if np.any(valid) and offers[valid].sum()>0 else None
    metrics={
        'mode':mode,'seed':seed,'envs':envs,'steps':steps,'route':'return_home' if return_home else 'no_return',
        'pdr_cohort':pdr,'pdr_valid_worlds':int(valid.sum()),'pdr_invalid_worlds':int(bad.sum()),
        'gcs_packets_offered_all_worlds':int(offers.sum()),'gcs_packets_delivered_all_worlds':int(receive.sum()),
        'gcs_packets_offered_valid_worlds':int(offers[valid].sum()),'gcs_packets_delivered_valid_worlds':int(receive[valid].sum()),
        'mac_retries_total':int(n['stats_retry'].numpy().sum()),
        'mac_drops_total':int(n['stats_drop'].numpy().sum()),
        'mac_ack_total':int(n['stats_mac_ack'].numpy().sum()),
        'data_e2e_events_total':int(n['stats_e2e'].numpy().sum()),
        'ttl_drops_total':int(n['stats_ttl'].numpy().sum()),
        'gcs_confirmed_mean':result['progress'][-1]['mean_gcs_confirmed'],
        'all40_gcs_worlds':result['progress'][-1]['all40_gcs_worlds'],
        'fatal_errors':int(result['progress'][-1]['failed']+result['progress'][-1]['geometry']+result['progress'][-1]['overflow'])
    }
    print('V271_PDR',json.dumps(metrics,sort_keys=True),flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(metrics,indent=2)+'\n')
    return metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--envs',type=int,default=16)
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--return-home',action='store_true')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--scenario',default='research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    run_pdr(a.mode,a.seed,a.envs,a.steps,a.return_home,a.scenario,a.device,a.output)

if __name__=='__main__':main()
