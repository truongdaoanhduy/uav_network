"""Real DS kernels plus signed V421 target credit; repeated cycles have a bounded budget."""
from dataclasses import replace

import pytest
import torch
import warp as wp

from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.mission_v79_reward_dispatch_v405 import launch_reward_v405
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
from baselines_clean.live_confirmation_reward_v421 import LiveConfirmationRewardV421


def world(envs=1,device='cpu'):
    return make_one_hop_world_v365(envs=envs,device=device,seed=44,hello_frame_bytes=82,
        neighbor82_v377=True,c3_gates_cognition_v401=True)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_real_false_negative_debits_and_reconfirmation_refunds_only_target_credit(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('requires Vast CUDA')
    w=world(device=device);b=w.buffers;net=w.network.data
    cell=int(torch.nonzero(wp.to_torch(b['truth'])[0])[0])
    for key in ('ledger_pos','ledger_neg'):wp.to_torch(net[key]).zero_()
    wp.to_torch(net['ledger_gen']).fill_(-1)
    hook=LiveConfirmationRewardV421(w)
    rewards=[];cognition=[]
    try:
        for tick,(positive,negative) in enumerate([(1,0),(2,0),(2,1),(3,1),(3,2),(4,2)],1):
            wp.to_torch(b['episode_step'])[0]=tick
            wp.to_torch(net['ledger_pos'])[0,6,0,cell]=positive
            wp.to_torch(net['ledger_neg'])[0,6,0,cell]=negative
            wp.to_torch(net['ledger_gen'])[0,6,0,cell]=tick
            launch_reward_v405(w);apply_zhang_reward_v288(w);hook.apply()
            rewards.append(float(b['v288_discovery_bonus'].numpy()[0]))
            cognition.append(float(b['v288_cognitive_bonus'].numpy()[0]))
            assert float(b['reward'].numpy()[0])==pytest.approx(float(b['reward_components'].numpy()[0].sum()),abs=1e-5)
        assert rewards==[0.,10.,-10.,10.,-10.,10.]
        assert cognition[0]>0 and cognition[1]>0 and cognition[2:]==[0.]*4
        assert sum(rewards)==10.
    finally:hook.close()


@pytest.mark.parametrize('gamma',[0.,.5,.99,1.])
@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_repeated_live_confirmation_cycles_cannot_exceed_first_discovery_budget(gamma,device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('requires Vast CUDA')
    w=world(device=device);b=w.buffers;hook=LiveConfirmationRewardV421(w)
    cell=int(torch.nonzero(wp.to_torch(b['truth'])[0])[0])
    discounted=0.
    try:
        for tick in range(101):
            wp.to_torch(b['episode_step'])[0]=tick+1
            active=1 if tick%2==0 else 0
            wp.to_torch(b['gcs_tp_active'])[0,cell]=active
            wp.to_torch(b['v288_crossed']).zero_()
            wp.to_torch(b['v288_discovery_bonus']).zero_()
            if tick==0:
                wp.to_torch(b['v288_crossed'])[0,cell]=1
                wp.to_torch(b['v288_discovery_bonus'])[0]=10.
            hook.apply()
            value=float(b['v288_discovery_bonus'].numpy()[0])
            discounted+=gamma**tick*value
            assert discounted<=10.+1e-5
    finally:hook.close()


def test_masked_reset_clears_only_the_selected_worlds_reward_state():
    w=world(2);hook=LiveConfirmationRewardV421(w)
    try:
        wp.to_torch(w.buffers['live_confirm_prev_v421']).fill_(1)
        selected=wp.array([1,0],dtype=wp.uint8,device='cpu')
        w._reset_with_device_mask(selected)
        previous=w.buffers['live_confirm_prev_v421'].numpy()
        assert not previous[0].any() and previous[1].all()
    finally:hook.close()


def test_reward_experiment_refuses_late_attach_or_incompatible_base():
    w=world();w.params=replace(w.params,enable_tp_unlatch=False)
    with pytest.raises(ValueError,match='strict C3'):LiveConfirmationRewardV421(w)
    w=world();wp.to_torch(w.buffers['episode_step']).fill_(1)
    with pytest.raises(ValueError,match='before the first rollout'):LiveConfirmationRewardV421(w)


def test_repeated_apply_in_one_step_is_idempotent():
    w=world();b=w.buffers;hook=LiveConfirmationRewardV421(w)
    try:
        cell=int(torch.nonzero(wp.to_torch(b['truth'])[0])[0])
        wp.to_torch(b['episode_step'])[0]=1
        wp.to_torch(b['gcs_tp_active'])[0,cell]=1
        wp.to_torch(b['v288_crossed'])[0,cell]=1
        wp.to_torch(b['reward'])[0]=10.
        hook.apply();hook.apply()
        assert float(b['reward'].numpy()[0])==10.
    finally:hook.close()


def test_world_checkpoint_carries_live_reward_state_and_version_contract():
    w=world();hook=LiveConfirmationRewardV421(w)
    restored=world();other=LiveConfirmationRewardV421(restored)
    try:
        wp.to_torch(w.buffers['live_confirm_prev_v421']).fill_(1)
        snapshot=w.export_state_dict()
        assert snapshot['v421_reward_contract']['version']=='V421_LIVE_CONFIRMATION_DELTA_1'
        restored.load_state_dict(snapshot)
        assert restored.buffers['live_confirm_prev_v421'].numpy().all()
        snapshot['v421_reward_contract']['version']='different-semantics'
        with pytest.raises(ValueError,match='reward contract mismatch'):
            restored.load_state_dict(snapshot)
    finally:hook.close();other.close()


def test_failed_allocation_cannot_leave_a_partially_attached_reward_hook(monkeypatch):
    w=world();before=set(w.buffers);original=wp.zeros;calls=[0]
    def fail_second(*args,**kwargs):
        calls[0]+=1
        if calls[0]==2:raise MemoryError('injected allocation failure')
        return original(*args,**kwargs)
    monkeypatch.setattr(wp,'zeros',fail_second)
    with pytest.raises(MemoryError):LiveConfirmationRewardV421(w)
    assert set(w.buffers)==before
    assert not hasattr(w,'_live_confirmation_hook_v421')
