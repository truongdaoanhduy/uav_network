"""CPU Warp RED/GREEN evidence for V395 audit B-01/E-01 and B-03/E-03.

Do not replace the scientific Zhang local uncertainty reward with a GCS oracle.
Xue blackout C3 gates TARGET VERIFICATION, not local sensing cognition.
"""

from dataclasses import replace

import pytest
import torch
import warp as wp

from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
from scripts.gpu.one_hop_world_v365 import OneHopWorldV365, make_one_hop_world_v365
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288


def _world():
    return make_one_hop_world_v365(envs=1, seed=44, device="cpu",
        hello_frame_bytes=82, neighbor82_v377=True,
        learned_ack_power_v392=True,
        c3_gates_cognition_v401=False)  # explicit historical Zhang local cognition ablation


def _seed_cell(world, *, dest, cid, count=20, origin=0):
    data=world.network.data
    wp.to_torch(data['ledger_pos'])[0,dest,origin,cid]=count
    wp.to_torch(data['ledger_gen'])[0,dest,origin,cid]=1


def test_b01_c3_keeps_local_information_and_requires_gcs_for_target_confirmation():
    w=_world()
    assert w.params.enforce_xue_blackout_c3_v395
    assert w.params.ds_aoi_eta == 0.0
    cid=int(torch.nonzero(wp.to_torch(w.buffers['truth'])[0])[0])
    _seed_cell(w,dest=0,cid=cid)
    apply_zhang_reward_v288(w)
    assert float(w.buffers['v288_cognitive_bonus'].numpy()[0]) == pytest.approx(30.,abs=0.01)
    assert float(w.buffers['v288_discovery_bonus'].numpy()[0]) == 0.0
    # Receiving the original evidence at GCS is a separate, later event.
    _seed_cell(w,dest=6,cid=cid)
    apply_zhang_reward_v288(w)
    assert float(w.buffers['v288_cognitive_bonus'].numpy()[0]) == pytest.approx(0.,abs=1e-4)
    assert float(w.buffers['v288_discovery_bonus'].numpy()[0]) == pytest.approx(10.,abs=1e-5)
    assert float(w.buffers['reward_components'].numpy()[0,1]) == pytest.approx(10.,abs=1e-5)


def _compose(mode, *, discovered_at_gcs):
    z=lambda f:torch.tensor([f],dtype=torch.float32)
    return compose_information_reward_v393(
        mission=z(40.), oracle_cognitive=z(30.), oracle_discovery=z(10.),
        gcs_information_gain=z(.5), peer_information_gain=z(0.),
        radio_energy_j=z(0.), mac_retry_timeouts=z(0.),
        failed=z(0.), radio_idle_baseline_j=z(0.), mode=mode,
        discovery_is_gcs_verified=discovered_at_gcs)


def test_b01_reward_composer_counts_gcs_verified_discovery_exactly_once():
    assert _compose('zhang_oracle_v392',discovered_at_gcs=True).item()==pytest.approx(41.)
    assert _compose('gcs_delivered_v393',discovered_at_gcs=True).item()==pytest.approx(11.)
    # An explicit local-discovery ablation must NOT appear as GCS-delivered credit.
    assert _compose('gcs_delivered_v393',discovered_at_gcs=False).item()==pytest.approx(1.)


def test_b03_neighbor82_has_no_implicit_legacy_v79_shaping():
    p=_world().params
    assert (p.r_tp,p.w_aoi,p.r_fp,p.fp_hold)==(0.,0.,0.,0.)
    assert p.w_blackout_aoi_v395==0.0


@pytest.mark.parametrize('case', ['true_target','false_alarm'])
def test_b03_real_warp_gcs_telemetry_without_legacy_reward(case):
    w=_world()
    t=wp.to_torch(w.buffers['truth'])[0]
    cid=int(torch.nonzero(t if case=='true_target' else t==0)[0])
    _seed_cell(w,dest=6,cid=cid)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dst=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    power=torch.full((1,6),.1,dtype=torch.float32)
    w.step_radio_power(xy,dst,power,power)
    components=w.buffers['reward_components'].numpy()[0]
    assert components[1]==pytest.approx(10. if case=='true_target' else 0.,abs=1e-5)
    assert components[2]==pytest.approx(0.,abs=1e-7)
    assert components[3]==pytest.approx(0.,abs=1e-7)
    # Disable the obsolete reward, but do not disable diagnosis/mission bookkeeping.
    assert int(w.buffers['gcs_tp' if case=='true_target' else 'gcs_fp'].numpy()[0,cid])==1


def test_b03_fail_closed_on_reintroducing_legacy_into_neighbor82():
    w=_world()
    with pytest.raises(ValueError,match='legacy'):
        OneHopWorldV365(replace(w.params,w_aoi=6.0),learned_ack_power_v392=True)


def test_b01_full_warp_adapter_gcs_delivered_keeps_gcs_target_bonus():
    """Checks actual adapter reward, not only the standalone reward composer."""
    from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
    adapter=WarpOneHopZeroSyncAdapter(
        num_envs=1,device='cpu',seed=44,horizon=12,
        learned_ack_power_v392=True,reward_mode='gcs_delivered_v393')
    w=adapter.world
    assert w.params.enforce_xue_blackout_c3_v395
    assert w.params.ds_aoi_eta==0.0
    cid=int(torch.nonzero(wp.to_torch(w.buffers['truth'])[0])[0])
    _seed_cell(w,dest=6,cid=cid)
    cont=torch.zeros((1,6,5),dtype=torch.float32)
    disc=torch.zeros((1,6),dtype=torch.int32)
    _,reward,_,_,_,info=adapter.step(cont,disc,auto_reset=False)
    bonus=wp.to_torch(w.buffers['v288_discovery_bonus']).clone()
    cognition=wp.to_torch(w.buffers['v288_cognitive_bonus']).clone()
    assert float(bonus[0])==pytest.approx(10.)
    expected=(info['reward_mission']-cognition
        +2.0*info['gcs_information_gain']
        -10.0*info['avoidable_radio_j']
        -0.02*info['mac_retry_timeouts'])
    torch.testing.assert_close(reward,expected,atol=3e-4,rtol=0)
