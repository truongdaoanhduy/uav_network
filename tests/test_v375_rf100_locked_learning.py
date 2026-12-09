"""V375 freeze: all radio controls capped at 0.1W, but MATD3 can still learn."""
from __future__ import annotations
import json, math, os, subprocess, sys
from pathlib import Path
import pytest, torch

from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
from scripts.gpu.compare_rf100_learner_v375 import (
    CAP, FLOOR, MODES, compare_three_modes_100mw_v375, verify_100mw_run_v375
)

ROOT=Path(__file__).resolve().parents[1]

def test_new_direct_training_and_actor_defaults_are_100mw_without_commandline_overrides():
    model=HybridMATD3V344(obs_dim=60,seed=44)
    assert model.learned_power_max_w==CAP
    trial=run_one_hop_cpu_v365(
        envs=2,steps=6,seed=44,batch_size=4,learning_starts=2,
        power_mode="learned_both",hello_frame_bytes=90,actor_obs_mode="nopeer60")
    assert trial["effective_hello_data_power_ceiling_w"]==CAP
    assert trial["max_learned_power_w"]==CAP
    assert trial["ack_power_w"]==CAP==trial["gcs_hello_power_w"]
    assert trial["max_p_hello_setting_w"]<=CAP+1e-6
    assert trial["max_p_data_setting_w"]<=CAP+1e-6
    # TD3 actor is delayed: final last_loss has actor_loss only on even updates.
    assert trial["training_updates"]==4
    assert trial["hello_power_learned"] and trial["data_power_learned"]
    assert trial["last_loss"]["actor_loss"] is not None

@pytest.mark.parametrize("fixed_hello",[False,True])
def test_learned_100mw_actor_and_td3_target_have_correct_power_range_and_gradients(fixed_hello):
    model=HybridMATD3V344(obs_dim=60,seed=44,
        fixed_hello_power_w=CAP if fixed_hello else None)
    raw=torch.zeros((2,6,model.actor_policy_cont_dim),requires_grad=True)
    a=model._policy_to_executed_cont(raw)
    assert a.shape==(2,6,4)
    physical_w=FLOOR+(.5-FLOOR)*(a[...,2:4]+1)/2
    assert float(physical_w.min())>=FLOOR-1e-6
    assert float(physical_w.max())<=CAP+1e-6
    if fixed_hello:
        torch.testing.assert_close(physical_w[...,0],torch.full((2,6),CAP))
        loss=physical_w[...,1].sum()
    else:
        loss=physical_w[...,0:2].sum()
    loss.backward()
    assert raw.grad is not None
    # Expected gradient = (0.1-0.025)/2 = 0.0375W per unit raw action.
    if fixed_hello:
        torch.testing.assert_close(raw.grad[...,2],torch.full_like(raw.grad[...,2],.0375),atol=1e-7,rtol=0)
    else:
        torch.testing.assert_close(raw.grad[...,2:4],torch.full_like(raw.grad[...,2:4],.0375),atol=1e-7,rtol=0)
    o=torch.zeros((2,6,60))
    o[...,9]=1
    o[...,-8]=1
    target=model._target_actions(o)
    watts=FLOOR+(.5-FLOOR)*(target[...,2:4]+1)/2
    assert float(watts.max())<=CAP+1e-6
    assert float(watts.min())>=FLOOR-1e-6

@pytest.mark.parametrize("frame,observation",[(90,"nopeer60"),(110,"compact90")])
@pytest.mark.parametrize("mode,heads",[
    ("fixed_both_learn_route",2),
    ("fixed_hello_learn_data",3),
    ("learned_both",4)
])
def test_real_phy_mac_matd3_all_three_modes_are_bounded_and_train(frame,observation,mode,heads):
    r=run_one_hop_cpu_v365(envs=2,steps=6,seed=44,batch_size=4,
        learning_starts=2,updates_per_step=1,
        power_mode=mode,hello_frame_bytes=frame,actor_obs_mode=observation,
        max_learned_power_w=CAP,
        fixed_hello_w_override=CAP if mode=="fixed_hello_learn_data" else None,
        ack_power_w=CAP,gcs_hello_power_w=CAP,max_events_per_step=16384)
    verify_100mw_run_v375(r,mode=mode,steps=6,envs=2)
    assert r['actor_continuous_learned_dim']==heads
    assert r['training_updates']==4
    assert r['max_p_hello_setting_w']<=CAP+1e-6
    assert r['max_p_data_setting_w']<=CAP+1e-6
    if mode=="fixed_both_learn_route":
        assert r['fixed_hello_power_w']==CAP==r['fixed_data_power_w']
        assert not r["hello_power_learned"] and not r["data_power_learned"]
    elif mode=="fixed_hello_learn_data":
        assert r['fixed_hello_power_w']==CAP and r['fixed_data_power_w'] is None
        assert not r["hello_power_learned"] and r["data_power_learned"]
    else:
        assert r['fixed_hello_power_w'] is None and r['fixed_data_power_w'] is None
        assert r["hello_power_learned"] and r["data_power_learned"]
    assert math.isfinite(r['last_loss']['critic_loss'])
    assert r['last_loss']['actor_loss'] is not None

def test_v375_two_frame_comparison_uses_all_three_modes_and_validates_cap():
    result=compare_three_modes_100mw_v375(
        seeds=(44,),envs=2,steps=5,batch_size=4,
        hello_frame_bytes=90,actor_obs_mode='nopeer60')
    assert len(result['runs'])==3
    assert set(result['aggregate'])==set(MODES)
    assert result['no_500mw_in_this_suite']
    assert result['all_modes_learn_xy_and_recipient']
    for run in result['runs']:
        assert run['ack_power_w']==CAP==run['gcs_hello_power_w']
        assert run['training_updates']==3
        assert run['max_p_hello_setting_w']<=CAP+1e-6
        assert run['max_p_data_setting_w']<=CAP+1e-6

def test_strict_100mw_guard_rejects_higher_or_inconsistent_battery_or_hardware():
    r=run_one_hop_cpu_v365(envs=2,steps=5,seed=44,batch_size=4,
        learning_starts=2,power_mode="learned_both",
        hello_frame_bytes=90,actor_obs_mode="nopeer60")
    verify_100mw_run_v375(r,mode="learned_both",steps=5,envs=2)
    for k,value in (("ack_power_w",.5),("gcs_hello_power_w",.5),
        ("max_p_hello_setting_w",.5),("max_p_data_setting_w",.5),
        ("mac_overflow_worlds",1),("training_updates",0)):
        bad=dict(r);bad[k]=value
        with pytest.raises(RuntimeError):
            verify_100mw_run_v375(bad,mode="learned_both",steps=5,envs=2)
    bad=dict(r);bad['energy_ack_tx_j']=r['energy_ack_tx_j']+100
    with pytest.raises(RuntimeError,match='energy'):
        verify_100mw_run_v375(bad,mode='learned_both',steps=5,envs=2)

def test_bare_cli_defaults_to_100mw_and_json_is_real(tmp_path):
    output=tmp_path/"run.json"
    cmd=[sys.executable,'scripts/gpu/train_one_hop_power_v365.py',
         '--envs','2','--steps','5','--batch','4',
         '--hello-frame-bytes','90','--actor-obs-mode','nopeer60',
         '--output',str(output)]
    env=os.environ.copy();env.pop('PYTHONPATH',None)
    finished=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,timeout=60)
    assert finished.returncode==0,finished.stderr[-1800:]
    out=json.loads(output.read_text())
    assert out['max_learned_power_w']==CAP
    assert out['effective_hello_data_power_ceiling_w']==CAP
    assert out['ack_power_w']==out['gcs_hello_power_w']==CAP
    assert out['training_updates']>0
    assert out['max_p_data_setting_w']<=CAP+1e-6
