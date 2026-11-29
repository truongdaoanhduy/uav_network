"""V152 optional feature flags: actual CPU packet+learner integration; frozen Warp protected."""
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"research/zhang_xue/src"))
from uav_network.experimental.v152_action_profiles import (
    Profile,Power,Relay,load_profile, cpu_components,cpu_one_step,frozen_integrity)

CFG=ROOT/"configs/actions"

@pytest.mark.parametrize("file,power,peer,cont,disc",[
    ("v152_xy_baseline.yaml",False,False,2,3),
    ("v152_xy_power_cpu.yaml",True,False,3,3),
    ("v152_xy_peer_cpu.yaml",False,True,2,7),
    ("v152_xy_power_peer_cpu.yaml",True,True,3,7),
])
def test_profile_contract(file,power,peer,cont,disc):
    p=load_profile(CFG/file)
    assert p.continuous_dim==cont and p.discrete_options==disc
    assert p.tx_power.enabled is power and p.relay.enabled is peer

def test_default_off_preserves_frozen():
    x=load_profile(CFG/"v152_choose_actions.yaml")
    assert x.backend=="warp" and not x.tx_power.enabled and not x.relay.enabled
    frozen_integrity(ROOT)

@pytest.mark.parametrize("power,peer",[(True,False),(False,True),(True,True)])
def test_warp_expansion_fails_closed(power,peer):
    with pytest.raises(NotImplementedError,match="Warp"):
        Profile(tx_power=Power(enabled=power),relay=Relay(enabled=peer)).validate()

def test_no_invalid_bool_coercion(tmp_path):
    data=(CFG/"v152_xy_baseline.yaml").read_text().replace("enabled: false","enabled: 'false'",1)
    p=tmp_path/"invalid.yaml";p.write_text(data)
    with pytest.raises(ValueError,match="boolean"):
        load_profile(p)

@pytest.mark.parametrize("lo,hi",[(0,.4),(.2,.1),(.5,.6),(float("nan"),.4)])
def test_power_limits_rejected(lo,hi):
    with pytest.raises(ValueError):
        Profile(tx_power=Power(min_w=lo,max_w=hi)).validate()

def test_packet_next_hop_not_falsely_claimed():
    with pytest.raises(NotImplementedError,match="packet next-hop"):
        Profile(relay=Relay(enabled=True,semantics="learned_packet_next_hop")).validate()

@pytest.mark.parametrize("file",["v152_xy_power_cpu.yaml",
                                  "v152_xy_peer_cpu.yaml",
                                  "v152_xy_power_peer_cpu.yaml"])
@pytest.mark.parametrize("algorithm",["matd3","masac"])
def test_real_cpu_one_step(file,algorithm):
    p=load_profile(CFG/file)
    res=cpu_one_step(p,ROOT,algorithm)
    assert res["cpu_step_pass"]
    assert res["continuous_dim"]==p.continuous_dim
    assert res["discrete_options"]==p.discrete_options
    assert all(p.tx_power.min_w<=v<=p.tx_power.max_w for v in res["tx_power_w"])
    assert np.isfinite(res["reward"])
    assert "HELLO/DV" in res["routing"]

@pytest.mark.parametrize("alg,file",[
    ("matd3","v152_xy_power_cpu.yaml"),
    ("masac","v152_xy_power_peer_cpu.yaml"),
    ("matd3","v152_xy_peer_cpu.yaml"),
    ("masac","v152_xy_power_cpu.yaml"),
    ("matd3","v152_xy_power_peer_cpu.yaml"),
    ("masac","v152_xy_peer_cpu.yaml"),
])
def test_real_cpu_optimizer_update(alg,file):
    import torch
    profile=load_profile(CFG/file)
    env,model,obs,mask=cpu_components(profile,ROOT,alg)
    batch_obs=np.stack((obs,obs),axis=0)
    actions=model.act_batch(batch_obs,deterministic=True)
    joint=batch_obs.reshape(2,-1)
    sample={
        "observation":batch_obs,"next_observation":batch_obs.copy(),
        "state":joint,"next_state":joint.copy(),
        "continuous":np.asarray(actions.continuous),
        "destination":np.asarray(actions.destination),
        "reward":np.array([1.,1.],dtype=np.float32),
        "terminated":np.zeros(2,dtype=np.float32),
    }
    data=model.update(sample)
    assert model.updates==1
    assert isinstance(data,dict)
    assert all(np.isfinite(v) for v in data.values() if isinstance(v,(float,int)))

def test_existing_baseline_config_and_python_not_modified():
    frozen_integrity(ROOT)


def test_peer_destination_index_excludes_own_uav():
    prof=load_profile(CFG/"v152_xy_peer_cpu.yaml")
    env, model, obs, mask=cpu_components(prof,ROOT,"matd3")
    for source in range(6):
        peers=[env._resolve_comm_dest(source,k) for k in range(1,6)]
        assert len(set(peers))==5
        assert source not in peers
        assert sorted(peers)==[i for i in range(6) if i!=source]
        assert env._resolve_comm_dest(source,0)==-1
        assert env._resolve_comm_dest(source,6)==6  # GCS
