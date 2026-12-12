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


def test_probe_does_not_report_stale_actor_gradient_on_critic_only_updates(tmp_path):
    import subprocess,sys,os,json
    root=__import__('pathlib').Path(__file__).resolve().parents[1]
    output=tmp_path/'run.json';probe=tmp_path/'probe.jsonl'
    cmd=[sys.executable,str(root/'scripts/audits/v281_matd3_saturation_gpu_audit.py'),
         '--mode','zhang_local55','--probe-every-updates','1',
         '--probe-output',str(probe),'--algorithm','matd3','--allow-experimental-physics',
         '--world-device','cpu','--learner-device','cpu','--envs','2','--steps','4',
         '--horizon','10','--batch-size','2','--learning-starts','2',
         '--replay-capacity','16','--updates-per-step','1','--output',str(output)]
    env=os.environ.copy();env['PYTHONPATH']='.:src:research/zhang_xue/src'
    result=subprocess.run(cmd,cwd=root,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr[-800:]
    rows=[json.loads(t) for t in probe.read_text().splitlines()]
    assert len(rows)==4
    assert rows[0]['updates']==1 and rows[0]['actor_gradient_norm'] is None
    assert rows[1]['updates']==2 and rows[1]['actor_gradient_norm'] is not None
    assert rows[2]['updates']==3 and rows[2]['actor_gradient_norm'] is None


def test_local55_probe_reports_native_ds_information_content():
    actors=nn.ModuleList(nn.Sequential(nn.Linear(55,2)) for _ in range(6))
    x=torch.zeros((12,6,55),dtype=torch.float32)
    x[...,14]=0.;x[...,15]=1.
    results=actor_logits_diagnostics(actors,x)
    local=results['local_ds_mass_stats']
    assert local['unknown_mass_eq_1_fraction']==1.
    assert local['target_mass_gt_0_fraction']==0.
    assert local['mean_target_mass']==0.
    x[0,0,14]=0.8;x[0,0,15]=0.2
    next_value=actor_logits_diagnostics(actors,x)['local_ds_mass_stats']
    assert next_value['target_mass_gt_0_fraction']==__import__('pytest').approx(1/(12*6), abs=1e-7)
    assert next_value['unknown_mass_eq_1_fraction']==__import__('pytest').approx(71/72, abs=1e-7)
