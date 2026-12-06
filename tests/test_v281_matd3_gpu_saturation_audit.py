"""Read-only MATD3 saturation monitor: threshold and logging contract."""
import torch
from torch import nn
from scripts.audits.v281_matd3_saturation_gpu_audit import actor_logits_diagnostics, build_cmd


def test_saturation_probe_reports_logit_not_exploration_noise():
    actors = nn.ModuleList(nn.Sequential(nn.Linear(55,2)) for _ in range(6))
    x=torch.zeros((32,6,55),dtype=torch.float32)
    with torch.no_grad():
        for a in actors:
            a[0].weight.zero_(); a[0].bias.zero_()
    r=actor_logits_diagnostics(actors,x)
    assert r['fraction_action_abs_gt_099']==0
    assert abs(r['tanh_derivative_mean']-1)<1e-7
    with torch.no_grad():
        for a in actors:
            a[0].bias.fill_(10.)
    r=actor_logits_diagnostics(actors,x)
    assert r['fraction_action_abs_gt_099']==1
    assert r['fraction_tanh_derivative_lt_1e3']==1
    assert r['pre_tanh_abs_mean']==10
    assert len(r['per_agent_action_saturation'])==6


def test_gpu_audit_runner_fixed_modes_and_fp32():
    args=['--algorithm','matd3','--world-device','cuda:0','--learner-device','cuda:0',
          '--output','/tmp/test.json']
    command=build_cmd('zhang_local55',args)
    assert command[command.index('--actor-observation-mode')+1]=='zhang_local55'
    assert command[command.index('--scenario')+1].endswith('scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml')
    assert command[command.index('--baseline-mode')+1]=='canonical_continuous'
    assert command[command.index('--replay-action-mode')+1]=='raw'
    assert '--allow-experimental-physics' not in command


def test_diagnostic_detects_directional_constant_action_not_just_abs_saturation():
    actors = nn.ModuleList(nn.Sequential(nn.Linear(55,2)) for _ in range(6))
    x=torch.randn((64,6,55),dtype=torch.float32)
    with torch.no_grad():
        for a in actors:
            a[0].weight.zero_()
            a[0].bias.copy_(torch.tensor([10.,-10.]))
    r=actor_logits_diagnostics(actors,x)
    assert r['fraction_action_abs_gt_099']==1.0
    assert len(r['per_agent_tanh_action_mean_xy'])==6
    assert r['per_agent_tanh_action_mean_xy'][0]==[1.,-1.]
    assert max(max(v) for v in r['per_agent_tanh_action_std_xy'])<1e-6
