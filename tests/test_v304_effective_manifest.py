"""Effective run provenance proves actual V298 settings, not misleading YAML."""
from pathlib import Path
from types import SimpleNamespace
import json
import pytest

from scripts.gpu.effective_manifest_v304 import make_effective_manifest,write_effective_manifest
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params

ROOT=Path(__file__).resolve().parents[1]
SC=ROOT/'research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml'
LEARNER=ROOT/'configs/learners/v85_canonical_matd3_masac_baseline.yaml'


def _fake_args(overrides):
    return SimpleNamespace(
        scenario=SC,learner_config=LEARNER,scenario_set=list(overrides),
        envs=2,seed=44,algorithm='matd3',actor_observation_mode='zhang_eq26_footprint95',
        matd3_reference_v295=True,learned_communication=False,
        zhang_force_action=True,zhang_reward_no_shield=True,zhang_reward_align_v288=True,
    )


def test_v298_derived_manifest_reflects_actual_peer_and_mule_flags(tmp_path):
    overrides=['enable_peer_dissemination=true','enable_data_mule_forwarding=true',
               'w_loc_team=0.0','exploration_reward_mode=ds_ignorance']
    a=_fake_args(overrides)
    p=GPUWorldV80Params.from_yaml(
        SC,envs=a.envs,device='cpu',seed=a.seed,
        scenario_overrides=tuple(overrides),cw_inclusive_upper=0,
        enable_strongest_capture=True,zhang_force_action=True,
        zhang_reward_no_shield=True,emit_pooled_observation=False,
    )
    assert p.enable_peer and p.enable_data_mule
    m=make_effective_manifest(params=p,args=a,source_sha256='a'*64,
                              git_commit='b'*40,git_dirty=False)
    assert m['world_params']['enable_peer'] is True
    assert m['world_params']['enable_data_mule'] is True
    assert m['world_params']['data_frame_profile']=='v300_legacy'
    assert m['world_params']['queue_capacity']==64
    assert m['actor_observation_mode']=='zhang_eq26_footprint95'
    f=write_effective_manifest(tmp_path/'result.json',m)
    assert json.loads(f.read_text())==m
    with pytest.raises(FileExistsError):
        write_effective_manifest(tmp_path/'result.json',m)


def test_conflicting_duplicate_overrides_fail_closed():
    a=_fake_args(['enable_peer_dissemination=true','enable_peer_dissemination=false'])
    p=GPUWorldV80Params.from_yaml(
        SC,envs=2,seed=44,device='cpu',cw_inclusive_upper=0,
        enable_strongest_capture=True,zhang_force_action=True,
        zhang_reward_no_shield=True,emit_pooled_observation=False,
    )
    with pytest.raises(ValueError,match='conflicting scenario override'):
        make_effective_manifest(params=p,args=a,source_sha256='a'*64,
                                git_commit='b'*40,git_dirty=False)
