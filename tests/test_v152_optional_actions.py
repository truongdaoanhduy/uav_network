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
