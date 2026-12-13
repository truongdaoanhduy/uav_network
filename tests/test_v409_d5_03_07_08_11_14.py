"""V409 D5-03/07/08/11/12/14: inherited fixes, adapter hotpath contract and power policy."""
import importlib
import inspect
from pathlib import Path
import pytest
import torch
import warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import (
    WarpOneHopZeroSyncAdapter,_fmt_eval_optional_v405)
from baselines_clean.matd3_benchmarl_fp32 import Neighbor82ActionAdapter

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d5_07_discarded_legacy_35d_peer_kernel_skipped_without_obs_drift(device,monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('Vast only')
    legacy=WarpOneHopZeroSyncAdapter(num_envs=2,device=device,seed=44,horizon=7)
    compact=WarpOneHopZeroSyncAdapter(num_envs=2,device=device,seed=44,horizon=7)
    legacy.world._v409_skip_discarded_peer_obs=False
    assert compact.world._v409_skip_discarded_peer_obs is True
    spy={'legacy':0,'compact':0}
    for world,key in ((legacy.world,'legacy'),(compact.world,'compact')):
        orig=world._launch
        def wrapper(kernel,*args,_orig=orig,_key=key,**kwargs):
            if 'observe_hello_peers_v89' in getattr(kernel,'__name__',''):
                spy[_key]+=1
            return _orig(kernel,*args,**kwargs)
        monkeypatch.setattr(world,'_launch',wrapper)
    a=legacy.reset(seed=44);b=compact.reset(seed=44)
    assert torch.equal(a,b)
    zeros=torch.zeros((2,6,5),device=device,dtype=torch.float32)
    mute=torch.zeros((2,6),device=device,dtype=torch.int32)
    for step in range(3):
        a=legacy.step(zeros,mute,auto_reset=False)[0]
        b=compact.step(zeros,mute,auto_reset=False)[0]
        assert torch.equal(a,b),step
    assert spy['legacy']>0 and spy['compact']==0

def test_d5_03_nullable_metric_formatter_crash_is_already_inherited():
    assert _fmt_eval_optional_v405(None)=='N/A'
    assert _fmt_eval_optional_v405(float('nan'))=='N/A'
    assert _fmt_eval_optional_v405(3.456)=='3.46'
    import baselines_clean.unified_e2e_train_eval_2xt4 as t
    src=inspect.getsource(t.run_training_process)
    assert "aoi={_fmt_eval_optional_v405(last_eval['eval_aoi_mean'])}" in src
    assert src.count("aoi={_fmt_eval_optional_v405")>=2

def test_d5_11_generic_adapter_limits_default_to_100mw_and_explicit_half_w_remains():
    x=Neighbor82ActionAdapter(cont_dim=5,disc_dim=8)
    assert x.power_scale == pytest.approx((.1-.025)/(.5-.025))
    y=Neighbor82ActionAdapter(cont_dim=5,disc_dim=8,power_cap_w=.5)
    assert y.power_scale==pytest.approx(1.)

def test_d5_08_unguarded_top_level_warp_imports_removed():
    root=Path(__file__).resolve().parents[1]
    for filename in ('scripts/gpu/compact_actor_obs_v404.py',
                     'scripts/gpu/network_peer_observation_v339.py',
                     'scripts/gpu/network_peer_observation_v347.py'):
        src=(root/filename).read_text()
        assert 'import warp as wp' not in src
        importlib.import_module(filename.removesuffix('.py').replace('/','.'))

def test_d5_14_spawned_evaluator_uses_strict_current_auto_reward_mode():
    import baselines_clean.unified_e2e_train_eval_2xt4 as t
    src=inspect.getsource(t._async_eval_worker)
    assert "args_dict.get(\"reward_mode\", \"auto\")" in src
    assert "zhang_oracle_v392" not in src
