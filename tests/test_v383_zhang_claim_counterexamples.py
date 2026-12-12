"""Counterexamples distinguish centralized reward from decentralized observation.

Zhang T-IV 2024 Eq.(26)-(28), DOI 10.1109/TIV.2024.3352581:
Eq.(28) is an upward threshold crossing, without truth or an ever-found latch.
"""
import numpy as np
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,hop_observation95_v365
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288

def test_unreceived_peer_evidence_cannot_change_actor_zero_observation():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    p=torch.full((1,6),.1)
    before=hop_observation95_v365(w,p,p).clone()
    n=w.network.data
    n['ledger_pos'].numpy()[0,1,1,:]=100
    n['ledger_gen'].numpy()[0,1,1,:]=0
    w._observe()
    after=hop_observation95_v365(w,p,p)
    torch.testing.assert_close(before[:,0],after[:,0],rtol=0,atol=0)

def test_upward_recrossing_reward_matches_eq28_and_is_independent_of_truth():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    from dataclasses import replace
    # The Zhang-only counterexample deliberately omits Xue's GCS/truth gate.
    w.params=replace(w.params,enforce_xue_blackout_c3_v395=False,
                     zhang_require_truth_v395=False,zhang_once_per_cell_v387=False)
    assert w.params.w_loc_team==0.  # legacy cognitive reward is disabled
    assert w.params.static_raw_count is True
    assert w.params.ds_aoi_eta==0.
    n=w.network.data;b=w.buffers
    c=int(np.flatnonzero(b['truth'].numpy()[0]==0)[0])
    n['ledger_gen'].numpy()[0,0,0,c]=0
    def evidence(positive,negative):
        n['ledger_pos'].numpy()[0,0,0,c]=positive
        n['ledger_neg'].numpy()[0,0,0,c]=negative
        apply_zhang_reward_v288(w)
        return int(b['v288_crossed'].numpy()[0,c])
    assert evidence(8,0)==1
    assert evidence(8,8)==0
    assert evidence(16,8)==1
    assert b['truth'].numpy()[0,c]==0  # Eq.(28) thresholds belief, not truth
