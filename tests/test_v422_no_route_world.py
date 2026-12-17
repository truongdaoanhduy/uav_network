"""V422 scenario checkpoint provenance must reject a V421 world before mutation."""
import copy
import pytest


def make():
    from baselines_clean.runtime_guards_v421 import make_env_v421
    return make_env_v421(use_warp=True,num_envs=1,obs_dim=91,cont_dim=5,disc_dim=8,
        horizon=4,device='cpu',seed=44,reward_mode='auto',strict_host_checks=False,
        contact_rule='v421_closed')


def test_world_checkpoint_is_versioned_and_cannot_be_loaded_as_v421():
    from baselines_clean.no_route_world_v422 import NoRouteWorldV422
    env=make();env.reset(seed=44);legacy=env.world.export_state_dict()
    h=NoRouteWorldV422(env.world)
    state=env.world.export_state_dict()
    assert state['v422_no_route_contract']==h.contract
    env.world.validate_state_dict(state)
    with pytest.raises(ValueError,match='V422'):env.world.validate_state_dict(legacy)
    bad=copy.deepcopy(state);bad['v422_no_route_contract']['version']='wrong'
    with pytest.raises(ValueError,match='V422'):env.world.load_state_dict(bad)
    other=make()
    with pytest.raises(ValueError):other.world.validate_state_dict(state)
    h.close();h.close()
    assert 'v422_no_route_mode' not in env.world.buffers
    env.world.validate_state_dict(legacy)
    env._closed_contact_rule_v421.close()
    other._closed_contact_rule_v421.close()
