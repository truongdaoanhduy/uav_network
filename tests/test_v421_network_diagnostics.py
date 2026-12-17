"""Passive counters expose admission, peer delivery, retries and ACK outcomes."""
import torch

from baselines_clean.rollout_diagnostics_v420 import RolloutDiagnosticsV420
from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter

COUNTERS={
    'peer':'stats_peer', 'e2e_ack':'stats_e2e',
    'retransmit_started':'stats_retransmit_started_v393',
    'ack_phy_ok':'source_direct_ack_phy_ok', 'ack_phy_fail':'source_direct_ack_phy_fail',
    'gcs_requested':'pdr_gcs_requested', 'gcs_admitted':'pdr_gcs_admitted',
    'gcs_offered':'pdr_gcs_offered', 'gcs_received':'pdr_gcs_received',
    'control_generated':'stats_control_generated_v312',
    'gcs_delay_us':'stats_gcs_delivery_delay_us_v312',
    'gcs_bits':'stats_gcs_delivery_bits_v312',
}


def test_network_counter_deltas_remain_separate_and_reset_only_ended_world():
    env=WarpOneHopZeroSyncAdapter(2,device='cpu',seed=44,horizon=10)
    env.reset(seed=44)
    diag=RolloutDiagnosticsV420(env)
    diag.capture()
    for key,field in COUNTERS.items():
        values=env.wp.to_torch(getattr(env.world.network.state,field))
        values.add_(torch.tensor([3,7],dtype=values.dtype))
    actual=diag.capture()
    for key in COUNTERS:
        assert torch.equal(actual['net_'+key+'_events'],torch.tensor([3.,7.])),key
    assert all(not diag.capture()['net_'+key+'_events'].any() for key in COUNTERS)
    env.wp.to_torch(env.world.buffers['done'])[0]=1
    diag.capture()
    for field in COUNTERS.values():
        env.wp.to_torch(getattr(env.world.network.state,field))[0]=0
    actual=diag.capture()
    for key in COUNTERS:
        assert not actual['net_'+key+'_events'].any(),key
