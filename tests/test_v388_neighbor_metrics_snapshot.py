from dataclasses import replace
import pytest
import warp as wp
import torch
from scripts.gpu import train_one_hop_power_v365 as trainer
from scripts.gpu.one_hop_metrics_v387 import accumulate_neighbor82_completed_v387
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67


def test_invalid_episode_does_not_destroy_explicit_valid_subset_metrics():
    n=trainer.make_one_hop_world_v365(envs=2,hello_frame_bytes=82,neighbor82_v377=True).network
    for key,values in {'pdr_gcs_offered':[10,4],'pdr_gcs_received':[8,2],
        'stats_gcs':[8,2],'stats_gcs_delivery_delay_us_v312':[80000,10000]}.items():
        wp.to_torch(n.data[key])[:]=torch.tensor(values)
    wp.to_torch(n.data['pdr_invalid'])[0,0]=1
    r=accumulate_neighbor82_completed_v387(n,[True,True])
    assert r['completed_pdr_percent'] is None # All-episode identity is invalid.
    assert r['invalid_episodes']==1 and r['completed_episodes']==2
    assert r['valid_completed_episodes']==1
    assert r['valid_completed_pdr_percent']==50.
    assert r['valid_mean_e2e_delay_ms']==5.


def test_public_snapshot_is_taken_before_terminal_world_reset(monkeypatch):
    factory=trainer.make_one_hop_world_v365
    def short(**kw):
        w=factory(**kw);w.params=replace(w.params,horizon=2)
        return w
    monkeypatch.setattr(trainer,'make_one_hop_world_v365',short)
    out=trainer.run_one_hop_cpu_v365(envs=1,steps=2,batch_size=2,replay_capacity=16,
        updates_per_step=0,power_mode='fixed_100mw',hello_frame_bytes=82,neighbor82_v377=True)
    snapshot=out['neighbor82_gcs_metrics']
    assert snapshot['rows'][0]['time_us']>=2000000
    assert snapshot['snapshot_scope']=='last_step_before_auto_reset'
    assert out['neighbor82_completed_gcs_v387']['completed_episodes']==1


def test_final_terminal_episode_is_finalized_in_production_snapshot(monkeypatch):
    factory = trainer.make_one_hop_world_v365

    def short(**kwargs):
        world = factory(**kwargs)
        world.params = replace(world.params, horizon=2)
        return world

    monkeypatch.setattr(trainer, 'make_one_hop_world_v365', short)
    out = trainer.run_one_hop_cpu_v365(envs=1, steps=2, batch_size=2,
        replay_capacity=16, updates_per_step=0, power_mode='fixed_100mw',
        hello_frame_bytes=82, neighbor82_v377=True)
    production = out['neighbor82_production_metrics']
    assert out['neighbor82_completed_gcs_v387']['completed_episodes'] == 1
    assert production['explicitly_finalized_heldout_worlds'] == 1
    assert production['completed_episodes_count'] == 1
