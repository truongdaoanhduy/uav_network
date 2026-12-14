"""The owner-selected strict C3 reward contains only mission components."""
import pytest
import torch
from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
from tests.test_v418_verified_adapter_reset import adapter

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_strict_c3_has_no_added_radio_or_retry_penalty(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('requires CUDA')
    mission=torch.tensor([10.,-100.],device=device);zero=torch.zeros_like(mission)
    reward=compose_information_reward_v393(mission=mission,oracle_cognitive=zero,
        oracle_discovery=zero,gcs_information_gain=zero,peer_information_gain=zero,
        radio_energy_j=torch.ones_like(mission),mac_retry_timeouts=torch.full_like(mission,5.),
        failed=torch.tensor([0,1],device=device),radio_idle_baseline_j=zero,
        mode='gcs_c3_strict_v401',discovery_is_gcs_verified=True,cognition_is_gcs_verified=True)
    torch.testing.assert_close(reward,mission,rtol=0,atol=0)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_adapter_pure_reward_keeps_actual_energy_debit_and_kpis(device):
    env=adapter(device)
    before=env.world.buffers['battery'].numpy().copy()
    cont=torch.zeros(2,6,5,device=device);disc=torch.zeros(2,6,dtype=torch.long,device=device)
    _,reward,_,_,_,info=env.step(cont,disc,auto_reset=False)
    torch.testing.assert_close(reward,info['reward_mission'],rtol=0,atol=0)
    assert (info['energy_j']>0).all()
    assert (info['funded_radio_j']>0).all()
    assert (env.world.buffers['battery'].numpy()[:,:6]<before[:,:6]).all()
