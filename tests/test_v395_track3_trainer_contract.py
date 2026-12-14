"""Track3 RED->GREEN integration and fail-closed production checks on CPU."""
from __future__ import annotations
import torch,pytest
from baselines_clean.fast_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter,build_parser,build_agent,build_replay_buffer,
    SyntheticNeighbor82Env,agent_act,
)


def test_t3_06_production_defaults_to_real_neighbor82_and_dual_gpu():
    a=build_parser().parse_args([])
    assert a.use_warp_world is True,'Production must not silently train a synthetic simulator'
    assert a.mode=='dual_seed'
    assert a.num_envs==1024 and a.replay_steps_per_env==977 and a.batch_size==2048


def test_t3_07_horizon_direct_factory_single_initialization(monkeypatch):
    from scripts.gpu import one_hop_world_v365 as mod
    called=[];original=mod.OneHopWorldV365.__init__
    def capture(self,*args,**kwargs):
        called.append(1)
        return original(self,*args,**kwargs)
    monkeypatch.setattr(mod.OneHopWorldV365,'__init__',capture)
    adapter=WarpOneHopZeroSyncAdapter(num_envs=1,device='cpu',seed=44,horizon=17)
    assert adapter.world.params.horizon==17
    assert len(called)==1, 'Previous adapter initialized 2 Warp worlds for horizon override'


def test_t3_08_compact90_actual_neighbor82_and_power_cap():
    # The historical 90D contract explicitly selects fixed ACK.
    adapter=WarpOneHopZeroSyncAdapter(num_envs=1,device='cpu',seed=44,horizon=17,
        compact_obs=True,learned_ack_power_v392=False)
    o=adapter.reset()
    assert o.shape==(1,6,90),('No silently disabled compact90',o.shape)
    c=torch.ones((1,6,4),dtype=torch.float32);c[...,:2]=0.
    _,r,term,trunc,done,info=adapter.step(c,torch.zeros((1,6),dtype=torch.uint8))
    w=adapter.world
    n=w.network.data
    assert (n['hello_power_setting'].numpy()[:,:6]<=.1000001).all()
    assert (n['data_power_setting'].numpy()[:,:6]<=.1000001).all()
    assert r.dtype==torch.float32 and info['reset_obs'].shape==o.shape


def test_t3_09_synthetic_pre_reset_next_obs_does_not_alias_reset_obs():
    env=SyntheticNeighbor82Env(2,obs_dim=90,horizon=1,device='cpu')
    obs=env.reset(seed=77)
    next_obs,rew,term,trunc,done,info=env.step(
        torch.zeros((2,6,4),dtype=torch.float32),torch.zeros((2,6),dtype=torch.uint8))
    assert done.tolist()==[1,1]
    assert next_obs.data_ptr()!=info['reset_obs'].data_ptr()
    assert next_obs.data_ptr()!=obs.data_ptr()
    assert next_obs[...,5].mean().item()==1.0
    assert info['reset_obs'][...,5].mean().item()==0.0


def test_t3_10_canonical_agent_and_replay_not_fallback():
    replay=build_replay_buffer(2,4,6,90,4,8,torch.device('cpu'))
    assert replay.__class__.__name__=='GpuRingReplayFP32'
    for algo in ('matd3','masac'):
        model=build_agent(algo,True,6,90,4,8,torch.device('cpu'),44)
        assert model.__class__.__name__.startswith('Canonical'),model.__class__.__name__


def test_t3_11_device_and_mode_fail_closed_without_driver():
    from baselines_clean.fast_train_eval_2xt4 import main
    if torch.cuda.is_available():pytest.skip('Requires CPU-only Sandbox for negative gate')
    with pytest.raises(RuntimeError,match='2 CUDA GPUs|CUDA GPUs|CUDA is not available'):
        main(['--mode','dual_seed','--outer-steps','1'])


def test_t3_12_synthetic_replay_bitexact_cpu_runner(tmp_path):
    from baselines_clean.fast_train_eval_2xt4 import main
    assert main(['--self-test','--mode','single_gpu','--algo','matd3',
        '--outer-steps','3','--num-envs','2','--batch-size','2',
        '--replay-steps-per-env','4','--eval-interval','0','--log-interval','3'])==0


def test_t3_13_reward_uses_v394_funded_radio_and_delivered_gcs_not_raw_mission():
    import warp as wp
    adapter=WarpOneHopZeroSyncAdapter(num_envs=1,device='cpu',seed=44,horizon=20,
        learned_ack_power_v392=False,reward_mode='zhang_oracle_v392')
    adapter.reset()
    c=torch.zeros((1,6,4),dtype=torch.float32)
    c[...,2:]=1.0
    _,rewards,_,_,_,info=adapter.step(c,torch.full((1,6),7,dtype=torch.uint8))
    assert info['reward_mode']=='zhang_oracle_v392'
    for key in ('reward_mission','gcs_information_gain','funded_radio_j',
                'avoidable_radio_j','mac_retry_timeouts'):
        assert key in info,key
    raw=info['reward_mission']
    failed=wp.to_torch(adapter.world.buffers['failed']).bool()
    shaping=(2.*info['gcs_information_gain'] - 10.*info['avoidable_radio_j']
             - .02*info['mac_retry_timeouts'])
    expected=raw+torch.where(failed,torch.zeros_like(shaping),shaping)
    torch.testing.assert_close(rewards,expected,rtol=1e-6,atol=1e-5)
    assert (info['funded_radio_j']>=info['avoidable_radio_j']).all()
    assert not torch.equal(raw,rewards),'V394 shaping must not silently become raw mission reward'


def test_t3_14_dual_seed_parent_pins_two_independent_gpu_processes(monkeypatch,tmp_path):
    from baselines_clean import fast_train_eval_2xt4 as runner
    seen=[]
    class Done:
        def wait(self):return 0
    def fake_spawn(command,env):
        seen.append((command,dict(env)))
        return Done()
    monkeypatch.setattr(runner.torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(runner.torch.cuda,'device_count',lambda:2)
    monkeypatch.setattr(runner.subprocess,'Popen',fake_spawn)
    cfg=runner.build_parser().parse_args(['--seed','44','--seed2','45',
        '--checkpoint-dir',str(tmp_path)])
    assert runner.launch_dual_seed_mode(cfg)==0
    assert len(seen)==2
    for idx,(cmd,env) in enumerate(seen):
        assert env['CUDA_VISIBLE_DEVICES']==str(idx)
        assert cmd[cmd.index('--seed')+1]==str(44+idx)
        assert cmd[cmd.index('--device')+1]=='cuda:0', 'Each CUDA-isolated child renumbers its GPU to 0'
        assert cmd[cmd.index('--mode')+1]=='single_gpu'
        assert '--checkpoint-dir' in cmd


def test_t3_15_checkpoint_manifest_admits_only_policy_not_exact_resume(tmp_path):
    from baselines_clean.fast_train_eval_2xt4 import main
    assert main(['--self-test','--mode','single_gpu','--algo','matd3',
        '--outer-steps','2','--num-envs','2','--batch-size','2',
        '--replay-steps-per-env','4','--eval-interval','0','--log-interval','2',
        '--checkpoint-dir',str(tmp_path)])==0
    import json
    files=list(tmp_path.glob('*_manifest.json'))
    assert len(files)==1
    metadata=json.loads(files[0].read_text())
    assert metadata['replay_not_saved'] and metadata['world_not_saved']
    assert not metadata['exact_resume_supported']
    pt=list(tmp_path.glob('*.pt'))
    assert len(pt)==1 and pt[0].stat().st_size>0
