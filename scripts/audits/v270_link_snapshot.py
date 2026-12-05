"""V270 matched snapshot PHY link-gain diagnostic. Never calls a learner.

Generates identical 6-UAV legal XY positions for each PHY profile and checks
scene/position SHA-256 parity. SNR is single-transmitter ideal, NOT packet PDR.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80

MODELS=('binary_nlos','multi_obstacle','rooftop_knife_edge')

def legal_sample(buildings,envs,seed):
    rng=np.random.default_rng(270000+seed)
    out=np.zeros((envs,6,2),dtype=np.float32)
    for e in range(envs):
        for u in range(6):
            for i in range(5000):
                x,y=rng.uniform(10.,990.,size=2)
                # A known 5m wall/building margin and 50m mutual safety.
                if any(abs(x-r[0])<=r[2]+5 and abs(y-r[1])<=-r[3]+5 for r in buildings[e]):
                    continue
                if u and np.any(np.linalg.norm(out[e,:u,:]-[x,y],axis=1)<52.):
                    continue
                out[e,u]=[x,y]
                break
            else:raise RuntimeError(f'Unable to sample legal position e={e} u={u}')
    return out


def hex_digest(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()[:24]

def stats(gain,noise,tx):
    present=gain>0
    power=tx*gain
    sinr_db=np.full(gain.shape,-np.inf,dtype=np.float64)
    sinr_db[present]=10*np.log10(power[present]/noise)
    gains_db=10*np.log10(gain[present])
    return {'pairs':int(gain.size),'endpoints_communicable':int(present.sum()),
            'fraction_zero':float(np.mean(~present)),
            'ideal_snr_above_6db_total':float(np.mean(sinr_db>=6.)),
            'ideal_snr_above_6db_nonzero':float(np.mean(sinr_db[present]>=6.)) if present.any() else 0.,
            'gain_db_q10_q50_q90':np.quantile(gains_db,[.1,.5,.9]).tolist() if present.any() else None}


def run(base_yaml,envs,seed,device):
    import yaml
    base=yaml.safe_load(Path(base_yaml).read_text())
    assert base['num_buildings']==20 and base['rect_building_height_m']==110.
    assert base['num_targets']==40 and base['uav_alt_m']==50.
    import tempfile
    reports=[];footprints=set();positions_hash=set()
    with tempfile.TemporaryDirectory(prefix='v270_link_') as folder:
        for model in MODELS:
            cfg=dict(base,rf_obstacle_model=model)
            path=Path(folder)/(model+'.yaml')
            path.write_text(yaml.safe_dump(cfg,sort_keys=False))
            params=GPUWorldV80Params.from_yaml(path,envs=envs,seed=seed,device=device)
            assert params.obstacle_model==model
            w=WarpParallelMissionV80(params)
            build=w.build_wp.numpy().reshape(envs,20,5)
            truth=w.buffers['truth'].numpy()
            bo=w.blackout_wp.numpy()
            spawn=w.buffers['positions'].numpy()
            footprints.add((hex_digest(build),hex_digest(truth),hex_digest(bo),hex_digest(spawn)))
            xy=legal_sample(build,envs,seed)
            pos=spawn.copy()
            pos[:,:6,:2]=xy
            wp.copy(w.buffers['positions'],wp.array(pos,dtype=wp.float32,device=device))
            positions_hash.add(hex_digest(pos))
            w._update_phy()
            gain=w.network.data['gain'].numpy()
            a2a=gain[:,:6,:6][:,np.triu_indices(6,1)[0],np.triu_indices(6,1)[1]].ravel()
            u2g=gain[:,:6,6].ravel()
            reports.append({'seed':seed,'envs':envs,'model':model,
                            'position_sha256_prefix':hex_digest(pos),
                            'map_sha256_prefix':hex_digest(build),
                            'a2a':stats(a2a,params.noise_power_w,params.tx_power_w),
                            'uav_gcs':stats(u2g,params.noise_power_w,params.tx_power_w)})
    if len(footprints)!=1 or len(positions_hash)!=1:
        raise RuntimeError('Unpaired scenes/positions between PHY modes')
    print('V270_SNAPSHOT_PAIRED_MAP_POSITIONS_PASS',seed,envs)
    for r in reports:
        for key in ('a2a','uav_gcs'):
            item=r[key]
            print('V270_LINK',seed,r['model'],key,
                  'zero_pct',round(item['fraction_zero']*100,2),
                  'isolated_6dB_total_pct',round(item['ideal_snr_above_6db_total']*100,2),
                  'gain_db_median',round(item['gain_db_q10_q50_q90'][1],2))
    return reports


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenario',default='research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--envs',type=int,default=8)
    parser.add_argument('--seeds',type=int,nargs='+',default=[44,45])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    records=[]
    for seed in args.seeds:records+=run(args.scenario,args.envs,seed,args.device)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
