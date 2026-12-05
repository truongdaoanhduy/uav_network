"""Paired static PHY snapshots, including a TWO simultaneous-TX SINR STRESS case.

The simultaneous stress case is NOT the actual 802.11 DCF MAC schedule and
MUST NOT be described as measured PDR or packet success probability.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import warp as wp

from scripts.audits.v270_link_snapshot import legal_sample,stats
from scripts.audits.v271_sinr_shadow_multipath_gpu import MODES,attach_shadow_multipath_world
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params


def sha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()[:24]


def stress_two_tx(gain,tx,noise,threshold=6.0):
    """Two concurrent transmitters to one receiver; intended tx=0, interferer=1.
    Also compare the intended tx=0 SINR and hypothetical solo SNR.
    """
    out={}
    for name,receiver in [('uav_gcs',6),('a2a',2)]:
        wanted=tx*gain[:,0,receiver]
        cci=tx*gain[:,1,receiver]
        valid=wanted>0
        solo=wanted/noise
        sinr=wanted/(noise+cci)
        out[name]={'pairs':int(len(wanted)),
                   'wanted_nonzero_pct':100*float(valid.mean()),
                   'solo_6db_pct':100*float(np.mean(solo>=10**(threshold/10))),
                   'with_one_concurrent_interferer_6db_pct':100*float(np.mean(sinr>=10**(threshold/10))),
                   'with_one_concurrent_interferer_given_signal_pct':100*float(np.mean(sinr[valid]>=10**(threshold/10))) if np.any(valid) else 0.,
                   'mean_receiver_interference_to_noise_ratio':float(np.mean(cci/noise))}
    return out


def run(seed:int,envs:int,device:str,scenario:str):
    reports=[];map_hashes=[];pos_hashes=[];reference_gain=None
    for mode in MODES:
        p=GPUWorldV80Params.from_yaml(scenario,envs=envs,seed=seed,device=device)
        if p.obstacle_model!='rooftop_knife_edge':raise ValueError('Expected rooftop PHY')
        w=attach_shadow_multipath_world(mode,seed)(p)
        b=w.build_wp.numpy().reshape(envs,20,5)
        spawn=w.buffers['positions'].numpy()
        map_hashes.append((sha(b),sha(w.buffers['truth'].numpy()),sha(w.blackout_wp.numpy()),sha(spawn)))
        xy=legal_sample(b,envs,seed)
        pos=spawn.copy()
        pos[:,:6,:2]=xy
        pos_hashes.append(sha(pos))
        wp.copy(w.buffers['positions'],wp.array(pos,dtype=wp.float32,device=device))
        w._update_phy()
        gain=w.network.data['gain'].numpy()
        assert np.all(np.isfinite(gain)) and np.all(gain>=0)
        assert np.max(np.abs(gain-gain.transpose(0,2,1)))<=1e-8
        if reference_gain is None:
            reference_gain=gain.copy()
        assert np.array_equal(gain==0,reference_gain==0),'Stochastic model changed the blackout/zero mask'
        live=reference_gain>0
        ratio_db=10*np.log10(np.maximum(gain[live].astype(np.float64),1e-200)/reference_gain[live].astype(np.float64))
        variation={'q05_q50_q95_db':np.quantile(ratio_db,[.05,.5,.95]).tolist(),
                   'links_changed_by_over_1db_pct':100*float(np.mean(np.abs(ratio_db)>1.0)),
                   'positive_link_count':int(live.sum())}
        tri=np.triu_indices(6,1)
        a2a=gain[:,:6,:6][:,tri[0],tri[1]].ravel()
        u2g=gain[:,:6,6].ravel()
        reports.append({'mode':mode,'seed':seed,'envs':envs,'map_hash':map_hashes[-1],
                        'positions_hash':pos_hashes[-1],
                        'gain_variation_vs_rooftop':variation,
                        'ideal_a2a':stats(a2a,p.noise_power_w,p.tx_power_w),
                        'ideal_uav_gcs':stats(u2g,p.noise_power_w,p.tx_power_w),
                        'two_tx_stress':stress_two_tx(gain.astype(np.float64),p.tx_power_w,p.noise_power_w)})
        print('V271_LINK',seed,envs,mode,
              'GCS_ideal_SNR6_pct',round(100*reports[-1]['ideal_uav_gcs']['ideal_snr_above_6db_total'],2),
              'A2A_ideal_SNR6_pct',round(100*reports[-1]['ideal_a2a']['ideal_snr_above_6db_total'],2),
              'two_TX_to_GCS_SINR6_pct',round(reports[-1]['two_tx_stress']['uav_gcs']['with_one_concurrent_interferer_6db_pct'],2),
              flush=True)
    if len(set(map_hashes))!=1 or len(set(pos_hashes))!=1:raise RuntimeError('Unpaired scenes or positions')
    print('V271_LINK_SCENE_PARITY_PASS',seed,envs,flush=True)
    return reports


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--envs',type=int,default=512)
    ap.add_argument('--seeds',type=int,nargs='+',default=[44,45])
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--scenario',default='research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml')
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();records=[]
    for seed in a.seeds:records+=run(seed,a.envs,a.device,a.scenario)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
