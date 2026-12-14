"""Unlatch rearms delivery while preserving the episode information budget."""
from dataclasses import replace
import pytest
import warp as wp
import torch
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387

def test_gcs_unlatch_rebases_uncertainty_then_pays_only_new_data():
    w=make_one_hop_world_v365(envs=1,device="cpu",seed=44,
         neighbor82_v377=True,hello_frame_bytes=82)
    w.params=replace(w.params,enable_tp_unlatch=True)
    b=w.buffers;n=w.network.data
    c=int(torch.nonzero(wp.to_torch(b["truth"])[0])[0])
    def gain(p,active,sticky,step):
        wp.to_torch(b["episode_step"])[0]=step
        wp.to_torch(b["gcs_tp_active"])[0,c]=active
        wp.to_torch(b["gcs_tp"])[0,c]=sticky
        wp.to_torch(n["ledger_gen"])[0,6,0,c]=step if p else -1
        wp.to_torch(n["ledger_pos"])[0,6,0,c]=p
        return float(gcs_information_gain_v387(w,freeze_confirmed_targets_v401=True)[0])
    g1=gain(1,0,0,1)
    g2=gain(2,1,1,2)
    assert g1>0.79 and g2>0.15
    assert int(b["gcs_info_frozen_v407"].numpy()[0,c])==1
    g3=gain(0,0,1,3)
    assert g3==pytest.approx(0.0,abs=1e-7)
    assert int(b["gcs_info_frozen_v407"].numpy()[0,c])==0
    assert float(b["gcs_min_u_v387"].numpy()[0,c])==pytest.approx(.04,abs=1e-5)
    g4=gain(1,0,1,4)
    assert g4==pytest.approx(0.0,abs=1e-7)
    g5=gain(2,1,1,5)
    assert g5==pytest.approx(0.0,abs=1e-7)
    assert int(b["gcs_info_frozen_v407"].numpy()[0,c])==1
