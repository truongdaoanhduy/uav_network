"""V409 D5-05 device-selective reset: bit-exact done rows and untouched survivors."""
import pytest,torch,warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("schema",["v395_91d","v404_92d_xue_zhang"])
def test_d5_05_masked_reset_exact_rows_and_no_world_alias(device,schema,monkeypatch):
    if device.startswith("cuda") and not torch.cuda.is_available():pytest.skip('Vast only')
    adapter=WarpOneHopZeroSyncAdapter(num_envs=2,device=device,horizon=5,seed=44,
        obs_schema_v404=schema)
    adapter.reset(seed=44)
    old=adapter.world.step_radio_power
    def force_partial_done(*args,**kwargs):
        out=old(*args,**kwargs)
        # Inject a terminal at device boundary after complete mission step,
        # before adapter snapshots done and clears it on GPU.
        wp.to_torch(adapter.world.buffers["done"])[0]=1
        wp.to_torch(adapter.world.buffers["terminated"])[0]=1
        return out
    monkeypatch.setattr(adapter.world,"step_radio_power",force_partial_done)
    invoked=[]
    launch=adapter.world._launch
    def spy(kernel,*args,**kwargs):
        invoked.append(getattr(kernel,'__name__',str(kernel)))
        return launch(kernel,*args,**kwargs)
    monkeypatch.setattr(adapter.world,"_launch",spy)
    p=torch.zeros((2,6,5),dtype=torch.float32,device=device)
    dst=torch.zeros((2,6),dtype=torch.int32,device=device)
    next_obs,reward,terminated,truncated,done,info=adapter.step(p,dst,auto_reset=True)
    assert int(done[0])==1 and int(done[1])==0
    reset_obs=info["reset_obs"]
    assert reset_obs.shape==next_obs.shape
    assert torch.equal(reset_obs[1],next_obs[1]),'Surviving replay observation changed by reset'
    reference=adapter._read_obs()
    assert torch.equal(reset_obs[0],reference[0]),'Reset terminal lane differs from full reference'
    assert all(torch.isfinite(x).all() for x in (reset_obs,next_obs))
    for suffix in ('_native_cell_local_fu_fp32_masked_v409',
            '_obstacle3_alive_masked_v409','_peer_slots6_sender_masked_v409',
            'mask_one_hop_masked_v409'):
        assert any(suffix in k for k in invoked),suffix

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_d5_05_no_dones_keep_next_obs_verbatim(device,monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('Vast only')
    adapter=WarpOneHopZeroSyncAdapter(num_envs=2,device=device,horizon=6,seed=44)
    adapter.reset(seed=44)
    # All episode lengths >=6, first step should not terminate.
    c=torch.zeros((2,6,5),dtype=torch.float32,device=device)
    d=torch.zeros((2,6),dtype=torch.int32,device=device)
    next_obs,rew,term,trunc,done,info=adapter.step(c,d,auto_reset=True)
    assert bool((done==0).all())
    assert torch.equal(info["reset_obs"],next_obs)
