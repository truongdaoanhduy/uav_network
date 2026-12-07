"""One production flow, no competing networking algorithms or hidden overrides."""
from __future__ import annotations
import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]


def _arg(cmd, key):
    i=cmd.index(key)
    return cmd[i+1]


def test_v313_one_network_and_one_training_algorithm():
    from scripts.gpu.train_fullflow import build_command
    cmd=build_command(['--output','/tmp/v313.json'])
    assert cmd[1].endswith('scripts/gpu/run_v81_real_rollout.py')
    assert _arg(cmd,'--v312-upstream-routing')=='dsdv'
    assert cmd.count('--v312-upstream-routing')==1
    assert '--v311-uavnetsim-single-source' in cmd
    assert '--v309-uavnetsim-borrowed-core' in cmd
    assert '--uavnetsim-warp-a2a-v298' in cmd
    assert '--canonical-v313' in cmd
    assert _arg(cmd,'--algorithm')=='matd3'
    assert _arg(cmd,'--actor-observation-mode')=='zhang_eq26_footprint95'
    assert '--zhang-reward-align-v288' in cmd
    assert '--zhang-force-action' in cmd
    assert '--zhang-reward-no-shield' in cmd
    assert '--learned-communication' not in cmd
    assert '--matd3-actor-bn' not in cmd
    assert '--scenario-set' not in cmd
    assert '--scenario' in cmd
    assert _arg(cmd,'--replay-backend')=='cuda_compact_fp32'
    assert int(_arg(cmd,'--replay-capacity')) % int(_arg(cmd,'--envs'))==0
    assert int(_arg(cmd,'--replay-capacity')) <=500000
    assert _arg(cmd,'--target-episodes')=='20000'
    assert _arg(cmd,'--updates-per-step')=='4'
    assert _arg(cmd,'--batch-size')=='2048'
    assert _arg(cmd,'--uniform-warmup-transitions')=='4096'


@pytest.mark.parametrize('forbidden',[
    ['--routing','greedy'], ['--v312-upstream-routing','greedy'],
    ['--scenario','other.yaml'],['--scenario-set','enable_peer_dissemination=true'],
    ['--algorithm','masac'], ['--learned-communication'],
    ['--v307-overlap-weighted-sinr'], ['--replay-backend','tensor'],
    ['--checkpoint-interval','100'],['--e2e-window','4'],
])
def test_v313_user_cannot_select_competing_network_modes(forbidden):
    from scripts.gpu.train_fullflow import build_command
    with pytest.raises((ValueError,SystemExit)):
        build_command(['--output','/tmp/v313.json',*forbidden])


def test_v313_fixed_mission_yaml_no_peer_app_dissemination():
    from scripts.gpu.train_fullflow import build_command
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from scripts.gpu.v311_uavnetsim_single_source import apply_v311_source_defaults
    from zhang_xue.configuration.loader import load_scenario
    from scripts.gpu.v312_uavnetsim_routing_contract import verify_v312_routing_source
    cmd=build_command(['--output','/tmp/v313.json'])
    sc=load_scenario(_arg(cmd,'--scenario'))
    assert sc.enable_peer_dissemination is False
    assert sc.enable_data_mule_forwarding is False
    p=GPUWorldV80Params.from_yaml(
        _arg(cmd,'--scenario'),envs=2,device='cpu',seed=44,
        **apply_v311_source_defaults(),routing_profile='dsdv',
        zhang_force_action=True,zhang_reward_no_shield=True,
        strict_braking_terminate=False,emit_pooled_observation=False,
    )
    assert p.queue_capacity==200
    assert p.obstacle_model=='uavnetsim_a2a'
    assert p.routing_profile=='dsdv'
    assert not p.enable_peer and not p.enable_data_mule
    assert p.horizon==1000
    assert p.num_buildings==10 and p.num_targets==15 and p.num_blackouts==3
    assert verify_v312_routing_source(ROOT,p)['status']=='V312_PINNED_ROUTING_SOURCE_PASS'


def test_v313_smoke_retains_flow_not_physics_changed():
    from scripts.gpu.train_fullflow import build_command
    cmd=build_command(['--smoke','--output','/tmp/v313.json'])
    assert _arg(cmd,'--envs')=='64'
    assert _arg(cmd,'--steps')=='5'
    assert _arg(cmd,'--target-episodes')=='0'
    assert _arg(cmd,'--batch-size')=='128'
    assert '--allow-no-updates' not in cmd
    assert _arg(cmd,'--algorithm')=='matd3'
    assert _arg(cmd,'--v312-upstream-routing')=='dsdv'


def test_v313_config_is_source_borrowed_and_launch_flags_not_hand_tuned():
    from scripts.gpu.train_fullflow import verify_profile_source
    result=verify_profile_source()
    assert result['single_routing']=='dsdv'
    assert result['phy']=='uavnetsim_a2a'
    assert result['source_pin']=='c2703f24eb58cdb557a5f67ded5c7b0368a964ed'



def test_v313_summary_rejects_foreign_or_incomplete_runs():
    from scripts.gpu.train_fullflow import make_compact_summary
    with pytest.raises(ValueError):
        make_compact_summary({'integration_pass':False})
    with pytest.raises(ValueError):
        make_compact_summary({'integration_pass':True,'v313_single_production_flow':False})


def test_v313_replay_exact_fp32_and_not_fake_500k():
    from scripts.gpu.train_fullflow import PROFILE, _compact_capacity
    from scripts.gpu.v196_cuda_compact_replay import compact_bytes
    assert _compact_capacity(1024,500000)==499712
    bytes_=compact_bytes(499712,1024,95,final_capacity=PROFILE.compact_final_capacity,
                         obs_storage_dtype='fp32')
    assert 1*2**30 < bytes_ < 2*2**30



def test_v313_canonical_scenario_has_no_copy_of_uavnetsim_phy_values():
    import yaml
    from scripts.gpu.train_fullflow import SCENARIO
    vals=yaml.safe_load(SCENARIO.read_text())
    assert vals['enable_peer_dissemination'] is False
    assert vals['enable_data_mule_forwarding'] is False
    assert vals['exploration_reward_mode']=='ds_ignorance'
    assert vals['w_loc_team']==0.0
    # Sourcing comes from generated UavNetSim source, NEVER independent YAML.
    for key in ('tx_power_w','mac_cca_threshold_dbm','mac_noise_power_w',
                'mac_snr_threshold_db','rf_per_building_loss_db'):
        assert key not in vals



def test_v313_learner_yaml_contains_only_matd3():
    import yaml
    from scripts.gpu.train_fullflow import LEARNER
    payload=yaml.safe_load(LEARNER.read_text())
    assert payload['runtime']['algorithm']=='matd3'
    assert 'matd3' in payload and 'masac' not in payload
    assert payload['matd3']['batch_size']==2048
    assert payload['matd3']['replay_capacity']==499712
    assert payload['matd3']['actor_batch_norm'] is False
    assert payload['matd3']['critic_batch_norm'] is False
    assert payload['matd3']['actor_layer_norm'] is False
    assert payload['matd3']['critic_layer_norm'] is False
    assert payload['runtime']['amp_mode']=='off'



def test_v313_config_file_mutation_is_rejected(tmp_path,monkeypatch):
    from scripts.gpu import train_fullflow as v
    bad=tmp_path/'modified_prod_scenario.yaml'
    bad.write_bytes(v.SCENARIO.read_bytes()+b'\n# unauthorized mutation\n')
    monkeypatch.setattr(v,'SCENARIO',bad)
    with pytest.raises(RuntimeError,match='sha256 mismatch'):
        v.verify_profile_source()



def test_v313_heldout_inherits_same_uavnetsim_network_as_training():
    from scripts.gpu.train_fullflow import (
        canonical_network_overrides,build_command,PROFILE
    )
    from scripts.gpu.v311_uavnetsim_single_source import apply_v311_source_defaults
    params=canonical_network_overrides()
    assert params['routing_profile']=='dsdv'
    assert params['e2e_window_per_destination']==1
    for key,val in apply_v311_source_defaults().items():
        assert params[key]==val
    full=build_command(['--output','/tmp/v313_full.json'])
    assert full[full.index('--eval-episodes')+1]=='1000'
    assert full[full.index('--eval-seed')+1]=='10044'
    smoke=build_command(['--smoke','--output','/tmp/v313_smoke.json'])
    assert '--eval-episodes' not in smoke
