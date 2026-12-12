"""V308 A5 pilot scenario-only smoke: 15m/s 5m/s² candidate, NOT frozen or trained."""
from pathlib import Path
import numpy as np,pytest,torch,warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288

ROOT=Path(__file__).resolve().parents[1]
SC=ROOT/"research/zhang_xue/configs/scenario_v308_A5_15mps_PILOT_CANDIDATE.yaml"

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_v308_a5_candidate_world_real_sensing_reward_network(device):
    if device=="cuda:0" and not wp.is_cuda_available(): pytest.skip("CUDA unavailable")
    p=GPUWorldV80Params.from_yaml(SC,envs=4,device=device,seed=44,
        zhang_force_action=True,zhang_reward_no_shield=True,r_tp=0.0,emit_pooled_observation=False,
        cw_inclusive_upper=0,enable_strongest_capture=True,pdr_cohort_v308_optin=True,
        overlap_weighted_sinr_optin=True,decouple_wait_ack=True,
        scenario_overrides=("w_loc_team=0.0","exploration_reward_mode=ds_ignorance"))
    assert (p.v_max_mps,p.a_max_mps2)==(15.0,5.0)
    assert (p.enable_peer,p.enable_data_mule)==(False,False) # A3 baseline as draft SSOT
    w=WarpParallelMissionV288(p)
    assert not w.buffers["geometry_error"].numpy().any()
    assert np.all(w.buffers["truth"].numpy().sum(axis=1)==15)
    assert int(w.network.data["pdr_cohort_v308_enabled"].numpy()[0])==1
    ctrl=torch.zeros((4,6,2),device=device,dtype=torch.float32)
    dest=torch.full((4,6),1,device=device,dtype=torch.int32)
    for step in range(3):
        w.step(wp.from_torch(ctrl),wp.from_torch(dest))
        rew=wp.to_torch(w.buffers["reward"])
        assert torch.isfinite(rew).all()
        assert (wp.to_torch(w.buffers["battery"])>=0).all()
    assert not w.network.data["pdr_invalid"].numpy().any()
