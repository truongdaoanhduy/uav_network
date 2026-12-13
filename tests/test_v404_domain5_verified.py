"""V404 Domain5 observability, lifetime KPIs, new/old actor schema and FP32 masks."""
from __future__ import annotations
import numpy as np,pytest,torch,warp as wp
from baselines_clean.domain5_kpis_v404 import mean_blackout_age_alive_v404
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter, evaluate_vectorized, _make_env)
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.network_peer_observation_v347 import _peer_slots_by_sender_id_v347
from zhang_xue.gpu.kernels.mission_v89_hello_peer import observe_hello_peers_v89
from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381


def test_d5_08_age_only_alive_and_empty_population_is_identified():
    age=torch.tensor([[2.,0.,4.],[0.,0.,0.]],dtype=torch.float32)
    alive=torch.tensor([[1,0,1],[0,0,0]],dtype=torch.uint8)
    out,cnt=mean_blackout_age_alive_v404(age,alive)
    torch.testing.assert_close(out,torch.tensor([3.,0.]),rtol=0,atol=0)
    torch.testing.assert_close(cnt,torch.tensor([2.,0.]),rtol=0,atol=0)


class _SyntheticAgent:
    def act(self, obs, explore=False):
        return (torch.zeros((*obs.shape[:2],5),dtype=torch.float32,device=obs.device),
            torch.ones((*obs.shape[:2],),dtype=torch.uint8,device=obs.device))


class _KpiTailWorld:
    """Every tick has visibly different KPIs; last two SILENT ticks are PDR-only."""
    def __init__(self, all_dead=False):
        self.t=0;self.actions=[];self.dead=all_dead
    def reset(self, seed=None):
        self.t=0;self.actions=[]
        return torch.zeros((2,6,91),dtype=torch.float32)
    def step(self,cont,disc,auto_reset=False):
        assert auto_reset is False
        self.t+=1
        self.actions.append(disc.clone())
        b=torch.full((2,),float(self.t),dtype=torch.float32)
        z=torch.zeros((2,),dtype=torch.uint8)
        info={
          'reset_obs':torch.zeros((2,6,91),dtype=torch.float32),
          'alive_count':torch.full((2,),0. if self.dead else 6.),
          'gcs_tx_count':b,
          'energy_j':b,
          'collision':(b>3.).to(torch.float32),
          'out_of_bounds':(b>3.).to(torch.float32),
          'aoi':b,
          'aoi_valid_uavs':torch.full((2,),0. if self.dead else 6.),
          'coverage':b/10.,
          'gcs_offered':b,
          'gcs_received':b,
          'overflow':z,
        }
        return info['reset_obs'],b,z,z,z,info


def test_d5_09_pdr_tail_does_not_count_as_learned_policy_kpis():
    env=_KpiTailWorld()
    res=evaluate_vectorized(_SyntheticAgent(),env,5,seed=44,eval_tail_silent_steps=2)
    assert res['eval_policy_steps']==3.
    assert res['eval_drain_steps']==2.
    assert res['eval_return_mean']==pytest.approx(1.+2.+3.)
    assert res['eval_ep_len_mean']==3.
    assert res['eval_energy_mean']==pytest.approx(1.+2.+3.)
    assert res['eval_collision_rate']==0.
    assert res['eval_coverage_mean']==pytest.approx(.3)
    assert res['eval_aoi_mean']==pytest.approx(2.)
    # PDR drainage advances its own counters for full 5 ticks.
    assert res['eval_gcs_offered']==10.
    assert res['eval_gcs_received']==10.
    assert all(torch.any(a!=0) for a in env.actions[:3])
    assert all(torch.all(a==0) for a in env.actions[3:])


def test_d5_08_all_dead_age_is_explicitly_undefined_not_fake_zero():
    env=_KpiTailWorld(all_dead=True)
    res=evaluate_vectorized(_SyntheticAgent(),env,5,seed=44,eval_tail_silent_steps=2)
    assert res['eval_aoi_mean'] is None
    assert res['eval_aoi_valid_episodes']==0.


def test_d5_07_optin_92d_and_default_91d_schemas_consistent():
    old=WarpOneHopZeroSyncAdapter(num_envs=2,device='cpu',seed=44,horizon=8)
    new=WarpOneHopZeroSyncAdapter(num_envs=2,device='cpu',seed=44,horizon=8,
                                 obs_schema_v404='v404_92d_xue_zhang')
    a=old.reset(seed=44)
    b=new.reset(seed=44)
    assert a.shape==(2,6,91)
    assert b.shape==(2,6,92)
    torch.testing.assert_close(b[...,:7],a[...,:7],rtol=0,atol=0)
    torch.testing.assert_close(b[...,7:9],-a[...,7:9],rtol=0,atol=0)
    torch.testing.assert_close(b[...,9:47],a[...,9:47],rtol=0,atol=0)
    ap=a[...,47:77].reshape(2,6,5,6)
    bp=b[...,47:77].reshape(2,6,5,6)
    torch.testing.assert_close(bp[...,:4],-ap[...,:4],rtol=0,atol=0)
    torch.testing.assert_close(bp[...,4:],ap[...,4:],rtol=0,atol=0)
    torch.testing.assert_close(b[...,77:83],a[...,77:83],rtol=0,atol=0)
    # V409 P0: 92D adds local Xue staleness BEFORE the trailing route mask.
    torch.testing.assert_close(b[...,84:92],a[...,83:91],rtol=0,atol=0)
    assert bool(((b[...,83]>=0)&(b[...,83]<=1)).all())
    with pytest.raises(ValueError,match='91D/92D'):
        new.load_state_dict({'schema':'V395_WARP_ADAPTER_STATE','num_envs':2,
            'learned_ack_power_v392':True,'obs_schema_v404':'v395_91d'})
    # Builder explicitly rejects ABI drift rather than creating wrong Actor.
    made=_make_env(use_warp=True,num_envs=1,obs_dim=92,cont_dim=5,disc_dim=8,
       horizon=4,device=torch.device('cpu'),seed=44)
    assert made.reset().shape==(1,6,92)


def test_d5_12_dead_prior_is_neutral_not_alive_minimum_rf():
    env=WarpOneHopZeroSyncAdapter(num_envs=1,device='cpu',seed=44,horizon=8)
    env.reset(seed=44)
    env.prior_hello.fill_(.025)
    env.prior_data.fill_(.025)
    env.prior_ack.fill_(.025)
    # A dead radio may still hold old decoded telemetry and prior actions.
    alive=wp.to_torch(env.world.network.data['radio_alive'])
    alive[0,0]=0
    obs=env._read_obs()
    torch.testing.assert_close(obs[0,0,80:83],torch.zeros(3),rtol=0,atol=0)
    torch.testing.assert_close(obs[0,1,80:83],-torch.ones(3),rtol=0,atol=0)


def test_d5_13_dead_receiver_never_observes_cached_packet_peers():
    w=make_one_hop_world_v365(envs=1,seed=44,device='cpu',hello_frame_bytes=82,
        neighbor82_v377=True,horizon=4)
    s=w.network
    wp.to_torch(s.data['now'])[0]=1000000
    wp.to_torch(s.data['hello_rx_at_us'])[0,0,1]=999999
    wp.to_torch(s.data['hello_rx_pose'])[0,0,1,:]=torch.tensor([333.,444.,5.,5.])
    wp.to_torch(s.data['radio_alive'])[0,0]=0
    peer=wp.zeros((1,6,35),dtype=wp.float32,device='cpu')
    wp.launch(_peer_slots_by_sender_id_v347,(1,6),
       [s.state,w.buffers['positions'],w.buffers['velocities'],peer,40.],device='cpu')
    out=peer.numpy()[0,0].reshape(5,7)
    assert np.all(out[:,4]==0.0)
    assert np.all(out[:,5:]==1.0)
    wp.launch(observe_hello_peers_v89,(1,6),
        [s.state,w.buffers['positions'],w.buffers['velocities'],w.buffers['obs'],40.],device='cpu')
    raw=w.buffers['obs'].numpy()[0,0,514:549].reshape(5,7)
    assert np.all(raw[:,4]==0.0)
    assert np.all(raw[:,5:]==1.0)


def test_d5_20_invalid_matured_cohort_has_no_numeric_goodput():
    w=make_one_hop_world_v365(envs=1,seed=44,device='cpu',hello_frame_bytes=82,
        neighbor82_v377=True,horizon=4)
    w.network.data['pdr_invalid'].fill_(1)
    r=read_neighbor82_gcs_metrics_v381(w.network)
    assert r['rows'][0]['cohort_invalid']
    assert r['rows'][0]['window_goodput_kbps'] is None

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d5_05_direct_compact_peer6_matches_original_91d_bitwise(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('GPU validated on Vast')
    from scripts.gpu.compact_actor_obs_v404 import hop_observation91_compact_v404
    from scripts.gpu.one_hop_world_v365 import hop_observation95_v365
    from scripts.gpu.compact_actor_obs_v370 import compact_peer_distance_v370
    env=WarpOneHopZeroSyncAdapter(num_envs=2,device=device,seed=44,horizon=8)
    env.reset(seed=44)
    prior=torch.full((2,6),.05,dtype=torch.float32,device=device)
    with env._warp_scope():
        old=compact_peer_distance_v370(
            hop_observation95_v365(env.world,prior,prior,max_power_w=.1,
              learner_device=device,prior_ack=prior,strict_host_checks=False),
            strict=False)
        new=hop_observation91_compact_v404(env.world,prior,prior,prior_ack=prior,
            learner_device=device,max_power_w=.1,strict_host_checks=False)
    assert old.shape==new.shape==(2,6,91)
    torch.testing.assert_close(new,old,rtol=0,atol=0)


def test_d5_18_multiplicity_retains_per_uav_counts_and_binary_rates():
    from baselines_clean.unified_e2e_train_eval_2xt4 import compute_v395_step_kpis
    pre=torch.full((2,6),100.,dtype=torch.float32)
    post=torch.full((2,6),99.,dtype=torch.float32)
    writeoff=torch.zeros_like(pre)
    viol=torch.tensor([[3,2,4],[0,0,0]],dtype=torch.int32)
    alive=torch.ones_like(pre,dtype=torch.bool)
    r=compute_v395_step_kpis(pre_battery=pre,post_battery=post,
            retirement_writeoff=writeoff,violations=viol,alive_after=alive)
    torch.testing.assert_close(r['collision'],torch.tensor([1.,0.]))
    torch.testing.assert_close(r['out_of_bounds'],torch.tensor([1.,0.]))
    torch.testing.assert_close(r['collision_uav_events'],torch.tensor([5.,0.]))
    torch.testing.assert_close(r['oob_uav_events'],torch.tensor([4.,0.]))
    torch.testing.assert_close(r['alive_count'],torch.tensor([6.,6.]))


@pytest.mark.parametrize('schema', ['v395_91d','v404_92d_xue_zhang'])
def test_d5_21_no_oracle_truth_access_in_actor_obs(schema):
    env=WarpOneHopZeroSyncAdapter(num_envs=2,device='cpu',seed=44,horizon=8,
                                  obs_schema_v404=schema)
    before=env.reset(seed=44)
    # Ground truth changes without sensor step must not affect actor view.
    # The Actor may access only its local DS from prior sensing and successfully
    # decoded neighbors, never the simulator's undisclosed truth map.
    truth=wp.to_torch(env.world.buffers['truth'])
    truth.bitwise_xor_(1)
    after=env._read_obs()
    torch.testing.assert_close(before,after,rtol=0,atol=0)


def test_d5_17_adapter_reports_pre_and_post_alive_explicitly():
    adapter=WarpOneHopZeroSyncAdapter(num_envs=1,device='cpu',seed=44,horizon=6)
    obs=adapter.reset(seed=44)
    action=torch.zeros((1,6,5),dtype=torch.float32)
    dest=torch.zeros((1,6),dtype=torch.uint8)
    _,_,_,_,_,info=adapter.step(action,dest,auto_reset=False)
    assert 'alive_count_pre_step' in info
    assert 'alive_count_post_step' in info
    torch.testing.assert_close(info['alive_count_post_step'],info['alive_count'])
    assert info['alive_count_pre_step'].shape==info['alive_count_post_step'].shape==(1,)
