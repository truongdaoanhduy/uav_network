"""V376 actor observation ABI: only prune FIXED HELLO/DATA previous actions."""
from __future__ import annotations
import copy,math
import pytest,torch
from scripts.gpu.local_power_obs_v376 import (
    prune_fixed_radio_obs_v376,actor_obs_dim_v376
)
from scripts.gpu.one_hop_world_v365 import (
    make_one_hop_world_v365,hop_observation95_v365,hop_mask_v365
)
from scripts.gpu.compact_actor_obs_v370 import compact_no_peer_v370,compact_peer_distance_v370
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365
from scripts.gpu.compare_localobs_radio_learning_v376 import compare_two_actor_obs_v376
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344

@pytest.mark.parametrize("base_dim",[60,90,95])
@pytest.mark.parametrize("mode,difference",[
    ("fixed_both_learn_route",2),("fixed_hello_learn_data",1),("learned_both",0)])
def test_exact_fixed_power_index_removal_preserves_every_other_feature(base_dim,mode,difference):
    s=torch.arange(2*6*base_dim,dtype=torch.float32).reshape(2,6,base_dim)
    s[...,-8:]=0
    s[...,-8]=1
    s[...,-10]=-0.6842105263157895
    s[...,-9]=-0.6842105263157895
    result=prune_fixed_radio_obs_v376(s,mode).clone()
    assert result.shape==(2,6,base_dim-difference)
    assert actor_obs_dim_v376(base_dim,mode)==base_dim-difference
    torch.testing.assert_close(result[...,9],s[...,9],rtol=0,atol=0)
    torch.testing.assert_close(result[...,-8:],s[...,-8:],rtol=0,atol=0)
    torch.testing.assert_close(result[...,:base_dim-10],s[...,:-10],rtol=0,atol=0)
    if mode=="fixed_both_learn_route":
        torch.testing.assert_close(result[...,-8:],s[...,-8:],rtol=0,atol=0)
    elif mode=="fixed_hello_learn_data":
        torch.testing.assert_close(result[...,-9:-8],s[...,-9:-8],rtol=0,atol=0)
    else:
        torch.testing.assert_close(result,s,rtol=0,atol=0)
    old=s.clone()
    s[...,-10:-8]=12345.
    if mode=="fixed_both_learn_route":
        torch.testing.assert_close(prune_fixed_radio_obs_v376(s,mode),result,rtol=0,atol=0)
    else:
        assert not torch.equal(prune_fixed_radio_obs_v376(s,mode),result)

@pytest.mark.parametrize("bad",[float("nan"),float("inf")])
def test_nonfinite_observation_rejected(bad):
    s=torch.zeros((1,6,60))
    s[0,0,0]=bad
    with pytest.raises(ValueError,match="Non-finite"):
        prune_fixed_radio_obs_v376(s,"fixed_both_learn_route")

def test_cannot_prune_wrong_schema_or_unsupported_eval_mode():
    s=torch.zeros((1,6,65))
    with pytest.raises(ValueError,match="canonical"):
        prune_fixed_radio_obs_v376(s,"learned_both")
    for mode in ("fixed_100mw","unknown"):
        with pytest.raises(ValueError):
            actor_obs_dim_v376(60,mode)
        with pytest.raises(ValueError):
            prune_fixed_radio_obs_v376(torch.zeros((1,6,60)),mode)
    with pytest.raises(ValueError,match="cannot prune"):
        run_one_hop_cpu_v365(envs=1,steps=1,
            power_mode="fixed_100mw",updates_per_step=0,
            prune_fixed_power_obs_v376=True)

@pytest.mark.parametrize("frame,mode,dims",[
    (90,"fixed_both_learn_route",58),
    (90,"fixed_hello_learn_data",59),
    (90,"learned_both",60),
    (110,"fixed_both_learn_route",88),
    (110,"fixed_hello_learn_data",89),
    (110,"learned_both",90),
])
def test_real_observation_preserves_discrete_onehop_mask_alive_sensing(frame,mode,dims):
    w=make_one_hop_world_v365(envs=2,seed=44,hello_frame_bytes=frame)
    last=torch.full((2,6),0.1)
    raw=hop_observation95_v365(w,last,last)
    base=compact_no_peer_v370(raw) if frame==90 else compact_peer_distance_v370(raw)
    obs=prune_fixed_radio_obs_v376(base,mode)
    assert obs.shape==(2,6,dims)
    torch.testing.assert_close(obs[...,9],base[...,9])
    torch.testing.assert_close(obs[...,-8:],hop_mask_v365(w).to(obs.dtype))
    torch.testing.assert_close(obs[...,:47],base[...,:47])
    model=HybridMATD3V344(obs_dim=dims,seed=44,
        fixed_hello_power_w=.1 if mode!="learned_both" else None,
        fixed_data_power_w=.1 if mode=="fixed_both_learn_route" else None)
    result=model.act(obs,epsilon=.6)
    assert result["continuous"].shape==(2,6,4)
    assert result["destination"].shape==(2,6)
    assert bool(obs[...,-8:].gather(-1,result["destination"].unsqueeze(-1)).all())
    assert model.critic1[0][0].in_features==6*(dims+4+8)
    assert model.actors[0][-1].out_features==(2 if mode=="fixed_both_learn_route" else
        3 if mode=="fixed_hello_learn_data" else 4)+8

@pytest.mark.parametrize("frame,obs_mode",[(90,"nopeer60"),(110,"compact90")])
@pytest.mark.parametrize("mode,expected_dim,heads",[
    ("fixed_both_learn_route",None,2),
    ("fixed_hello_learn_data",None,3),
    ("learned_both",None,4),
])
def test_real_phy_mac_reward_replay_two_critics_actor_update(frame,obs_mode,mode,expected_dim,heads):
    data=run_one_hop_cpu_v365(
        envs=2,steps=8,batch_size=4,seed=44,learning_starts=2,
        updates_per_step=1,power_mode=mode,
        hello_frame_bytes=frame,actor_obs_mode=obs_mode,
        max_learned_power_w=.1,ack_power_w=.1,gcs_hello_power_w=.1,
        prune_fixed_power_obs_v376=True,max_events_per_step=16384)
    expected=(60 if frame==90 else 90)-(4-heads)
    assert data['actor_obs_dim']==expected
    assert data['pruned_obs_dim_count']==4-heads
    assert data['actor_obs_base_dim']==(60 if frame==90 else 90)
    assert data['actor_continuous_learned_dim']==heads
    assert data['replay_transitions_generated']==16
    assert data['training_updates']==6
    assert data['mac_overflow_worlds']==0
    assert data['ack_power_w']==data['gcs_hello_power_w']==.1
    assert .025<=data['mean_p_hello_w']<=.100001
    assert .025<=data['mean_p_data_w']<=.100001
    assert data['hello_packets']>0
    assert data['gcs_packets']+data['peer_packets']>0
    assert all(math.isfinite(data['last_loss'][k]) for k in ('critic_loss','actor_loss'))
    assert data['last_loss']['updates']==6
    assert math.isclose(
        data['radio_energy_j']+data['energy_flight_j'],
        data['energy_total_battery_drain_j'],rel_tol=1e-6,abs_tol=.05)

@pytest.mark.parametrize("frame,mode",( (90,'nopeer60'),(110,'compact90')))
def test_v376_two_conditions_full_flow_pilot_report(frame,mode):
    r=compare_two_actor_obs_v376(seeds=(44,),envs=2,steps=6,batch_size=4,
        hello_frame_bytes=frame,actor_obs_mode=mode)
    assert r['actor_obs_when_learning']==(60 if frame==90 else 90)
    assert r['actor_obs_without_radio_learning']==r['actor_obs_when_learning']-2
    assert len(r['runs'])==2
    assert {x['power_mode'] for x in r['runs']}=={
        'fixed_both_learn_route','learned_both'}
    assert r['aggregate']['fixed_both_learn_route']['critic_joint_feature_dim']==6*(r['actor_obs_without_radio_learning']+12)
    assert r['aggregate']['learned_both']['critic_joint_feature_dim']==6*(r['actor_obs_when_learning']+12)


@pytest.mark.parametrize("override",[{"max_learned_power_w":.5},{"ack_power_w":.5},{"gcs_hello_power_w":.5},{"fixed_hello_w_override":.05}])
def test_pruned_obs_fails_closed_when_reset_power_could_differ_from_fixed_power(override):
    base=dict(envs=1,steps=2,seed=44,batch_size=2,
              learning_starts=1,updates_per_step=1,
              power_mode="fixed_hello_learn_data",
              max_learned_power_w=.1,hello_frame_bytes=90,actor_obs_mode="nopeer60",
              ack_power_w=.1,gcs_hello_power_w=.1,prune_fixed_power_obs_v376=True)
    base.update(override)
    with pytest.raises(ValueError):
        run_one_hop_cpu_v365(**base)

def _copy_sequential_remove_constant_input(source,dest,removed,constant):
    """Analytically absorb fixed observation constants into Linear bias."""
    with torch.no_grad():
        first_src=source[0];first_dst=dest[0]
        keep=[j for j in range(first_src.in_features) if j not in set(removed)]
        assert len(keep)==first_dst.in_features
        first_dst.weight.copy_(first_src.weight[:,keep])
        first_dst.bias.copy_(
            first_src.bias+first_src.weight[:,removed].sum(-1)*constant)
        for i in (2,4):
            dest[i].load_state_dict(source[i].state_dict())

@pytest.mark.parametrize("base_dim",[60,90])
def test_fixed_radio_compaction_exact_actor_and_critic_function_parity_after_weight_projection(base_dim):
    """Same fixed 0.1W linear function before/after dropping two constants.

    Frozen checkpoints require a deliberate weight conversion to keep action
    numerical identity; this checks equivalence of the *representation*.
    """
    cap_norm=2.*(.1-.025)/(.5-.025)-1.
    full=HybridMATD3V344(obs_dim=base_dim,seed=44,
        fixed_hello_power_w=.1,fixed_data_power_w=.1)
    compact=HybridMATD3V344(obs_dim=base_dim-2,seed=45,
        fixed_hello_power_w=.1,fixed_data_power_w=.1)
    obs_removed=[base_dim-10,base_dim-9]
    critic_removed=[]
    for u in range(6):
        critic_removed.extend([
            u*(base_dim+4+8)+base_dim-10,
            u*(base_dim+4+8)+base_dim-9,
        ])
    for src_models,dst_models,drop in [
        (full.actors,compact.actors,obs_removed),
        (full.target_actors,compact.target_actors,obs_removed),
        (full.critic1,compact.critic1,critic_removed),
        (full.critic2,compact.critic2,critic_removed),
        (full.target_critic1,compact.target_critic1,critic_removed),
        (full.target_critic2,compact.target_critic2,critic_removed),
    ]:
        for src,dst in zip(src_models,dst_models):
            _copy_sequential_remove_constant_input(src,dst,drop,cap_norm)
    torch.manual_seed(219)
    obs=torch.randn((2,6,base_dim))
    obs[...,9]=1.
    obs[...,-10:-8]=cap_norm
    obs[...,-8:]=0
    obs[...,-8]=1.
    obs[...,-1]=1.
    compact_obs=prune_fixed_radio_obs_v376(obs,'fixed_both_learn_route')
    a=full.act(obs,deterministic=True)
    b=compact.act(compact_obs,deterministic=True)
    torch.testing.assert_close(a["continuous"],b["continuous"],rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(a["one_hot"],b["one_hot"],rtol=0,atol=0)
    joint_full=full._joint(obs,a["continuous"],a["one_hot"])
    joint_compact=compact._joint(compact_obs,b["continuous"],b["one_hot"])
    for src_models,dst_models in ((full.critic1,compact.critic1),
                                  (full.critic2,compact.critic2)):
        for src,dst in zip(src_models,dst_models):
            torch.testing.assert_close(src(joint_full),dst(joint_compact),
                                       rtol=1e-5,atol=1e-5)
    torch.manual_seed(77)
    targ_a=full._target_actions(obs)
    torch.manual_seed(77)
    targ_b=compact._target_actions(compact_obs)
    torch.testing.assert_close(targ_a,targ_b,rtol=1e-5,atol=1e-6)


def test_v376_strict_configs_have_two_matching_different_actor_sizes():
    from pathlib import Path
    from scripts.gpu.train_localobs_v376 import parse_v376_localobs_config
    for frame,base in ((90,60),(110,90)):
        for tag,sub in (("fixed",2),("learned",0)):
            name=f"v376_hello{frame}_{tag}_actor{base-sub}.json"
            data=parse_v376_localobs_config(Path("configs")/name)
            assert data['actor_obs_dim']==base-sub
            assert data['max_learned_power_w']==data['ack_power_w']==data['gcs_hello_power_w']==.1
            assert data['prune_fixed_power_obs_v376'] is True


def test_v376_config_rejects_wrong_obs_or_500mw_or_disabled(tmp_path):
    import json
    from pathlib import Path
    from scripts.gpu.train_localobs_v376 import parse_v376_localobs_config
    original=json.loads(Path("configs/v376_hello90_fixed_actor58.json").read_text())
    p=tmp_path/"config.json"
    for key,value in (
        ("actor_obs_dim",60),
        ("enabled",False),
        ("max_learned_power_w",.5),
        ("ack_power_w",.5),
        ("gcs_hello_power_w",.5),
        ("hello_frame_bytes",110),
        ("power_mode","fixed_hello_learn_data"),
        ("prune_fixed_power_obs_v376",False),
    ):
        bad=dict(original);bad[key]=value;p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            parse_v376_localobs_config(p)
    bad=dict(original);bad['unexpected_extra']="not allowed"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match="fields"):
        parse_v376_localobs_config(p)


@pytest.mark.parametrize('dim,fixed_hello,fixed_data',[
    (58,None,None),(58,.1,None),(58,.5,.5),
    (88,None,None),(88,.1,None),(88,.5,.5),
    (59,None,None),(59,.1,.1),(59,.5,None),
    (89,None,None),(89,.1,.1),(89,.5,None),
])
def test_pruned_actor_abi_fails_closed_on_inconsistent_radio_heads(dim,fixed_hello,fixed_data):
    with pytest.raises(ValueError,match='pruned observation'):
        HybridMATD3V344(obs_dim=dim,seed=44,
            fixed_hello_power_w=fixed_hello,
            fixed_data_power_w=fixed_data)
