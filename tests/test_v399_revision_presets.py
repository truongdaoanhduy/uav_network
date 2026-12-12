"""User-specified zero/False must override, not silently select a preset default."""
from dataclasses import asdict
import pytest
import torch
from baselines_clean import unified_e2e_train_eval_2xt4 as runner
from baselines_clean.fast_matd3_simbav2_fp32 import FastMATD3SimbaV2Config, FastMATD3SimbaV2FP32


def build(algo, **kw):
    return runner.build_agent(algo, False, 2, 12, 4, 2, torch.device('cpu'), 44,
                              num_envs=4, **kw)


@pytest.mark.parametrize('algo', ['matd3', 'masac'])
def test_canonical_explicit_false_and_zero_override_preset(algo):
    kw = dict(q1_preset='q1_layernorm', use_layer_norm=False, critic_warmup_updates=0)
    if algo == 'matd3': kw['matd3_pre_tanh_l2'] = 0.
    cfg = build(algo, **kw).cfg
    assert cfg.use_layer_norm is False
    assert cfg.critic_warmup_updates == 0
    if algo == 'matd3': assert cfg.pre_tanh_l2_weight == 0.


def test_fast_explicit_zero_disables_cap_and_warmup():
    cfg = build('fast_matd3_simbav2', q1_preset='v399_stable',
                actor_head_bound_max=0., critic_warmup_updates=0).cfg
    assert cfg.actor_head_bound_max == 0.
    assert cfg.critic_warmup_updates == 0
    assert cfg.small_head_init and cfg.deterministic_c51


def test_fast_config_partial_override_matches_keyword_path():
    kw = dict(preset='v399_stable', actor_head_bound_max=1., num_agents=2,
              obs_dim=12, disc_dim=2, num_envs=4, actor_hidden_dim=16,
              critic_hidden_dim=16, num_atoms=11)
    a = FastMATD3SimbaV2FP32(FastMATD3SimbaV2Config(**kw), device='cpu')
    b = FastMATD3SimbaV2FP32(device='cpu', **kw)
    assert asdict(a.cfg) == asdict(b.cfg)


@pytest.mark.parametrize('algo,preset', [
    ('matd3','v399_stable'), ('masac','v399_stable'),
    ('fast_matd3_simbav2','q1_layernorm'), ('flash_masac_dist','q1_layernorm'),
    ('flash_masac_dist','v399_stable')])
def test_inapplicable_presets_are_rejected(algo,preset):
    with pytest.raises(ValueError, match='preset'): build(algo,q1_preset=preset)


@pytest.mark.parametrize('algo,kw', [
    ('matd3',dict(actor_head_bound_max=2.5)),
    ('masac',dict(actor_head_bound_max=2.5)),
    ('fast_matd3_simbav2',dict(use_layer_norm=True)),
    ('flash_masac_dist',dict(use_layer_norm=True))])
def test_inapplicable_controls_are_rejected(algo,kw):
    with pytest.raises(ValueError): build(algo,**kw)


def test_cli_distinguishes_unspecified_from_explicit_controls():
    parser = runner.build_parser()
    default = parser.parse_args([])
    for k in ('use_layer_norm','actor_head_bound_max','critic_warmup_updates','matd3_pre_tanh_l2'):
        assert getattr(default,k) is None
    args = parser.parse_args(['--no-use-layer-norm','--actor-head-bound-max','0',
                              '--critic-warmup-updates','0','--matd3-pre-tanh-l2','0'])
    assert args.use_layer_norm is False and args.actor_head_bound_max == 0
    assert args.critic_warmup_updates == 0 and args.matd3_pre_tanh_l2 == 0


def test_dual_seed_forwarding_preserves_explicit_zero_and_false(monkeypatch):
    args = runner.build_parser().parse_args(['--algo','matd3','--q1-preset','q1_layernorm'])
    args.use_layer_norm=False;args.critic_warmup_updates=0;args.matd3_pre_tanh_l2=0.
    commands=[]
    class Child:
        def __init__(self,cmd,**kw):commands.append(cmd)
        def wait(self):return 0
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:2)
    monkeypatch.setattr(runner.subprocess,'Popen',Child)
    assert runner.launch_dual_seed_mode(args)==0
    for cmd in commands:
        assert '--no-use-layer-norm' in cmd
        assert cmd[cmd.index('--critic-warmup-updates')+1]=='0'
        assert float(cmd[cmd.index('--matd3-pre-tanh-l2')+1])==0.
