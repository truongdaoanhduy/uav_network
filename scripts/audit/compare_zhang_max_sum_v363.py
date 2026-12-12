#!/usr/bin/env python3
"""Fixed-trajectory audit of Zhang Eq.(16) MAX versus origin-unique SUM.

Uses current production Warp DS arithmetic, real sensing and DSDV PHY/MAC worlds.
No production fused DS kernel, Actor/critic, reward, replay, or locked gate is
modified. Counterfactual MAX/SUM only evaluate the *same* collected evidence.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/zhang_xue/src")]

from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
from scripts.gpu.train_joint_radio_v345 import _obs95
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79

NUM_UAVS = 6
GCS_ID = 6
GRID_CELLS = 400
THRESHOLD = .95
OMEGA1 = 30.
OMEGA2 = 10.


@wp.kernel
def _mass_from_source_counts_v363(
    positive: wp.array(dtype=wp.float32),
    negative: wp.array(dtype=wp.float32),
    masses: wp.array2d(dtype=wp.float32),
    logmf: wp.float64,
    logme: wp.float64,
):
    i = wp.tid()
    m = _ds_v79(positive[i], negative[i], logmf, logme)
    masses[i, 0] = m[0]
    masses[i, 1] = m[1]
    masses[i, 2] = m[2]


def mass_via_real_warp_ds(positive: np.ndarray, negative: np.ndarray, logmf: float, logme: float) -> np.ndarray:
    """Calls the current production Warp `_ds_v79`."""
    assert positive.shape == negative.shape
    size = positive.size
    p = wp.array(np.ascontiguousarray(positive.reshape(-1), dtype=np.float32), dtype=wp.float32, device='cpu')
    n = wp.array(np.ascontiguousarray(negative.reshape(-1), dtype=np.float32), dtype=wp.float32, device='cpu')
    out = wp.empty((size, 3), dtype=wp.float32, device='cpu')
    wp.launch(_mass_from_source_counts_v363, dim=size, inputs=[p, n, out, float(logmf), float(logme)], device='cpu')
    return out.numpy().reshape(*positive.shape, 3)


def two_modes_on_origin_counts(pos: np.ndarray, neg: np.ndarray, logmf: float, logme: float):
    """Per receiver: shape (env, origin=6, cell=400), not copied-peer duplicates.

    Zhang MAX Eq16 separately over positive and negative *sensor counts*.
    V362 SUM separately over each unique origin's cumulative counts.
    """
    assert pos.ndim == 3 and pos.shape[1:] == (NUM_UAVS, GRID_CELLS)
    assert neg.shape == pos.shape
    out = {}
    for mode, operation in (('max', np.max), ('sum', np.sum)):
        positive = operation(pos, axis=1, dtype=np.float32) if mode == 'sum' else operation(pos, axis=1)
        negative = operation(neg, axis=1, dtype=np.float32) if mode == 'sum' else operation(neg, axis=1)
        out[mode] = mass_via_real_warp_ds(positive, negative, logmf, logme)
    return out


def synthetic_cases(mf: float, me: float):
    logmf, logme = math.log1p(-mf), math.log1p(-me)
    setups = {
        'two_independent_1_positive_each': ([(1,0),(1,0)], 'two independent sensor readings'),
        'one_source_2_positive': ([(2,0)], 'same two readings held by ONE origin'),
        'two_independent_2_positive_each': ([(2,0),(2,0)], 'four independent readings total'),
        'opposing_1_positive_1_negative': ([(1,0),(0,1)], 'two independent conflicting readings'),
        'mixed_3_positive_vs_2_negative': ([(3,0),(0,2)], 'one UAV positive, another negative'),
        'all_unknown': ([], 'no observation'),
    }
    result={}
    for case,(counts,description) in setups.items():
        p=np.zeros((1, NUM_UAVS,GRID_CELLS),dtype=np.float32)
        n=np.zeros_like(p)
        for u,(a,b) in enumerate(counts): p[0,u,0]=a;n[0,u,0]=b
        masses=two_modes_on_origin_counts(p,n,logmf,logme)
        result[case]={'origins':counts,'description':description}
        for k,v in masses.items():
            result[case][k]={'positive_mass':round(float(v[0,0,0]),7),
                              'negative_mass':round(float(v[0,0,1]),7),
                              'ignorance_mass':round(float(v[0,0,2]),7),
                              'confirmed_at_095':bool(v[0,0,0]>=THRESHOLD)}
    return result


def _own_origin_counts(net) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    p=net['ledger_pos'].numpy(); n=net['ledger_neg'].numpy(); g=net['ledger_gen'].numpy()
    ids=np.arange(NUM_UAVS)
    own_present=g[:,ids,ids,:]>=0
    own_p=np.where(own_present,p[:,ids,ids,:],0).astype(np.float32)
    own_n=np.where(own_present,n[:,ids,ids,:],0).astype(np.float32)
    gcs_present=g[:,GCS_ID,:,:]>=0
    gcs_p=np.where(gcs_present,p[:,GCS_ID,:,:],0).astype(np.float32)
    gcs_n=np.where(gcs_present,n[:,GCS_ID,:,:],0).astype(np.float32)
    return own_p,own_n,gcs_p,gcs_n,own_present


def run_live_same_trace(*,envs:int,steps:int,seed:int):
    if envs<=0 or steps<=0 or steps>1000:raise ValueError('invalid rollout shape')
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Opt into SUM solely for this historical MAX/SUM comparison. Other
    # current world defaults (GCS scope, truth and once-per-cell) stay active.
    world=make_radio_energy_world_v345(envs=envs,seed=seed,enabled=True,
                                       idle_power_w=.20,rx_power_w=.25,
                                       zhang_max_fusion_v364=False)
    params=world.params
    assert params.static_raw_count and params.ds_aoi_eta==0 and params.confirm_th==THRESHOLD
    production_scope='gcs' if params.enforce_xue_blackout_c3_v395 else 'team'
    production_above=np.zeros((envs,GRID_CELLS),dtype=bool)
    production_check={'scope':production_scope,'mode':'sum','checked_env_steps':0,
                      'cognitive_reward':0.,'discovery_reward':0.}
    model=HybridMATD3V344(obs_dim=95,device='cpu',seed=seed)
    last_hello=torch.full((envs,NUM_UAVS),.1)
    last_data=last_hello.clone()
    truth=world.buffers['truth'].numpy().astype(bool)
    previous={scope:{mode:np.zeros((envs,GRID_CELLS,3),dtype=np.float32)
                     for mode in ('max','sum')} for scope in ('team','gcs')}
    for scope in previous:
        for mode in previous[scope]:previous[scope][mode][:,:,2]=1.
    total={scope:{mode:{'cognitive_reward_equivalent':0.,'crossing_reward_equivalent':0.,
                              'true_target_confirmed_cell_steps':0,'false_target_confirmed_cell_steps':0,
                              'final_target_confirmations':0,'final_false_confirmations':0,
                              'final_mean_ignorance':0.,'changed_steps':0,'cell_mass_differences':0}
                         for mode in ('max','sum')} for scope in ('team','gcs')}
    cross_cells=0; different=0; sampled=0; snapshot_worlds_done=0
    snapshot_gcs_known=0; valid_steps=0
    gcs_delivery_total=0; latest_real=world.network.data['stats_gcs'].numpy()
    for t in range(steps):
        obs=_obs95(world,last_hello,last_data).detach().clone()
        act=model.act(obs,epsilon=1.0)
        cont=act['continuous'].detach().clone()
        dest=act['destination'].to(torch.int32).contiguous()
        hello=(.025+(.5-.025)*(cont[...,2]+1.)/2.).contiguous()
        data=(.025+(.5-.025)*(cont[...,3]+1.)/2.).contiguous()
        world.step_radio_power(wp.from_torch(cont[...,:2].contiguous()),
                               wp.from_torch(dest),hello,data)
        last_hello,last_data=hello.detach(),data.detach()
        net=world.network.data
        own_p,own_n,gcs_p,gcs_n,own_present=_own_origin_counts(net)
        cross_cells += int(np.count_nonzero(np.count_nonzero(own_present,axis=1)>=2))
        different += int(np.count_nonzero(np.logical_or(own_p.max(axis=1)!=own_p.sum(axis=1),
                                                       own_n.max(axis=1)!=own_n.sum(axis=1))))
        sampled+=envs*GRID_CELLS
        snapshot_worlds_done+=int(np.count_nonzero(world.buffers['done'].numpy()))
        snapshot_gcs_known=int((net['ledger_gen'].numpy()[:,GCS_ID,:,:]>=0).any(axis=1).sum())
        blocked=np.logical_or(world.buffers['post_step_blocked'].numpy()!=0,
                              world.buffers['failed'].numpy()!=0).reshape(-1)
        eligible=~blocked
        valid_steps += int(eligible.sum())
        for scope,(p,n) in {'team':(own_p,own_n),'gcs':(gcs_p,gcs_n)}.items():
            masses=two_modes_on_origin_counts(p,n,float(world.logmf),float(world.logme))
            for mode,m in masses.items():
                before=previous[scope][mode]
                delta=(before[:,:,2]-m[:,:,2]).sum(axis=1)*OMEGA1
                crossing=(np.logical_and(m[:,:,0]>=THRESHOLD,before[:,:,0]<THRESHOLD)).sum(axis=1)*OMEGA2
                if scope==production_scope and mode=='sum':
                    # The paper-style counterfactual crossing below is not
                    # the current task reward: apply its actual truth/once
                    # contract independently when checking the live kernel.
                    found=m[:,:,0]>=THRESHOLD
                    if params.zhang_require_truth_v395:
                        found=found & truth
                    discovery=(found & ~production_above).sum(axis=1)*OMEGA2
                    expected_cognitive=np.where(eligible,delta,0.)
                    expected_discovery=np.where(eligible,discovery,0.)
                    np.testing.assert_allclose(expected_cognitive,
                        world.buffers['v288_cognitive_bonus'].numpy(),atol=1.e-3,rtol=2.e-4)
                    np.testing.assert_allclose(expected_discovery,
                        world.buffers['v288_discovery_bonus'].numpy(),atol=1.e-5,rtol=0.)
                    if params.zhang_once_per_cell_v387:
                        production_above[eligible] |= found[eligible]
                    else:
                        production_above[eligible] = found[eligible]
                    production_check['checked_env_steps'] += envs
                    production_check['cognitive_reward'] += float(expected_cognitive.sum())
                    production_check['discovery_reward'] += float(expected_discovery.sum())
                total[scope][mode]['cognitive_reward_equivalent']+=float(delta[eligible].sum())
                total[scope][mode]['crossing_reward_equivalent']+=float(crossing[eligible].sum())
                total[scope][mode]['changed_steps']+=int(np.count_nonzero(np.logical_and(eligible,np.any(np.abs(m-before)>1.e-6,axis=(1,2)))))
                total[scope][mode]['true_target_confirmed_cell_steps']+=int((np.logical_and(m[:,:,0]>=THRESHOLD,truth)&eligible[:,None]).sum())
                total[scope][mode]['false_target_confirmed_cell_steps']+=int((np.logical_and(m[:,:,0]>=THRESHOLD,~truth)&eligible[:,None]).sum())
                total[scope][mode]['cell_mass_differences']+=int(np.count_nonzero(np.abs(m[:,:,0]-masses['max' if mode=='sum' else 'sum'][:,:,0])>1.e-5))
                if t==steps-1:
                    total[scope][mode]['final_target_confirmations']=int(np.logical_and(m[:,:,0]>=THRESHOLD,truth).sum())
                    total[scope][mode]['final_false_confirmations']=int(np.logical_and(m[:,:,0]>=THRESHOLD,~truth).sum())
                    total[scope][mode]['final_mean_ignorance']=round(float(m[:,:,2].mean()),7)
                before[eligible]=m[eligible]
        if np.any(net['overflow'].numpy()):raise AssertionError('MAC overflow: invalid comparison')
        latest_real=net['stats_gcs'].numpy()
    gcs_delivery_total=int(np.sum(latest_real))
    return {
        'profile':'V397_CURRENT_WORLD_FIXED_TRAJECTORY_POSTHOC_DS_COMPARISON',
        'envs':envs,'steps':steps,'seed':seed,
        'scenario':{'ds_mf':params.ds_mf,'ds_me':params.ds_me,'confirm_threshold':THRESHOLD,
                    'ds_aoi_eta':params.ds_aoi_eta,'static_raw_count':bool(params.static_raw_count),
                    'routing':'DSDV + UavNetSim-based PHY/MAC','reward_cognitive_coefficient':OMEGA1,'reward_crossing_coefficient':OMEGA2,
                    'enforce_xue_blackout_c3':bool(params.enforce_xue_blackout_c3_v395),
                    'require_truth':bool(params.zhang_require_truth_v395),
                    'once_per_cell':bool(params.zhang_once_per_cell_v387)},
        'production_reward_check':production_check,
        'actual_gcs_packet_count_at_end':gcs_delivery_total,
        'gcs_known_cells_at_end':snapshot_gcs_known,
        'world_steps_with_eligible_reward':valid_steps,
        'worlds_done_across_snapshots':snapshot_worlds_done,
        'team_cell_samples':sampled,
        'team_cell_snapshots_with_two_or_more_original_sensors':cross_cells,
        'team_cell_snapshots_with_max_not_equal_to_sum_count':different,
        'results':total,
        'interpretation':'Both variants use identical current-world origin-resolved sensors and network packet delivery. MAX vs SUM is evaluated post hoc using production Warp DS. The counterfactual crossing metric is ungated; production_reward_check separately checks the actual scope, truth, once-per-cell and blocked-world rules. This is not a frozen V362 reproduction. Actions come from an UNTRAINED random-exploration Hybrid MATD3 actor using SUM-based observation; no actor updates or counterfactual MAX policy interaction.',
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--envs',type=int,default=64)
    ap.add_argument('--steps',type=int,default=12)
    ap.add_argument('--seeds',type=int,nargs='+',default=[43,44])
    ap.add_argument('--output',required=True)
    a=ap.parse_args()
    result={'modes':{'max':'Zhang Eq(16): MAX positive/negative separately across six own-origin cumulative sensor counts',
                     'sum':'V362: SUM positive/negative separately across unique original UAV counts, no receiver-copy double counting'},
            'synthetic_cases':synthetic_cases(.8,.8),
            'rollouts':[run_live_same_trace(envs=a.envs,steps=a.steps,seed=seed) for seed in a.seeds],
            'production_code_modified':False,'cuda_parity':'NOT_TESTED',
            'device':'Warp CPU',
            'policy_training':'NONE; untrained HybridMATD3V344 act epsilon=1.0, fixed RNG',
            'training_under_max':'NOT_PERFORMED',
            'method':'fixed identical original UAV data and real network rollouts; counterfactual offline fusion with actual Warp _ds_v79'}
    path=Path(a.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print('SYNTHETIC',json.dumps(result['synthetic_cases'],ensure_ascii=False))
    for sample in result['rollouts']:
        print('ROLLOUT',json.dumps(sample,ensure_ascii=False))
    print('OUTPUT',path)


if __name__=='__main__':main()
