"""V233 direct XY launch rather than polar parametric sampling."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v233_direct_xy_gcs_200m.yaml'


def test_sample_launch_xy_uses_uniform_proposals_and_rejection():
    from zhang_xue.environment.random_scene_v230 import sample_launch_sector
    class DirectRng:
        def __init__(self):
            self.calls=0
            self.xy=[199.,199., 20.,20., 30.,35., 125.,33., 73.,30.,
                     18.,105., 135.,133., 130.,45., 65.,135., 180.,50.,
                     75.,76., 35.,185., 170.,90., 66.,30., 22.,160.,
                     130.,130., 70.,70., 20.,90., 165.,70., 75.,180.]
        def uniform(self,lo,hi):
            assert lo==0 and hi==200.0
            self.calls+=1
            if self.calls > len(self.xy):
                raise RuntimeError('unexpected unbounded retries')
            return self.xy[self.calls-1]
    rng=DirectRng()
    pts=sample_launch_sector(rng)
    assert pts.shape==(6,2)
    assert rng.calls>12  # First candidate (199,199) is outside the 200m circle
    assert np.all(np.linalg.norm(pts,axis=1) <=200)
    assert all(np.linalg.norm(pts[i]-pts[j])>50 for i in range(6) for j in range(i))


def test_v233_warp_32_world_real_reset_and_target_scenario():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.communication.common import is_in_blackout
    c=load_scenario(SCENARIO)
    assert (c.uav_initialization,c.launch_radius_m,c.blackout_shape)==('gcs_quarter_disk',200.,'circle')
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(SCENARIO,envs=32,device='cpu',seed=44))
    assert not w.buffers['geometry_error'].numpy().any()
    assert not w.buffers['failed'].numpy().any()
    assert np.all(w.buffers['truth'].numpy().sum(axis=1)==25)
    pos=w.buffers['positions'].numpy()
    assert np.all(pos[:,:6,:2]>=10)
    assert np.all(np.linalg.norm(pos[:,:6,:2].astype(np.float64),axis=2)<=200)
    for e in range(32):
        for i in range(6):
            for j in range(i):
                assert np.linalg.norm(pos[e,i,:2].astype(np.float64)-pos[e,j,:2].astype(np.float64))>50
        assert np.array_equal(pos[e,6],[0.,0.,0.])
        blackouts=w.blackout_wp.numpy()[e*5:e*5+5]
        assert all(not is_in_blackout(pos[e,u],blackouts,shape='circle') for u in range(6))


def test_million_direct_xy_warp_report():
    r=json.loads((ROOT/'docs/v233_direct_xy/warp_cpu_1048576_direct_xy.json').read_text())
    assert r['sampled_warp_cpu_scene_resets']==1048576
    assert all(r[x]==0 for x in ('bad_spawns','unplaceable_scene_worlds',
                'buildings_overlapping_spawn','blackouts_covering_spawn','repeated_full_six_uav_layouts'))
    assert 50<r['min_accepted_pair_m']
    assert r['max_radius_m']<=200
