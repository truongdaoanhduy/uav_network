"""Unsupported legacy execution modes must not silently discard V421 contact physics."""
from types import SimpleNamespace
import pytest

@pytest.mark.parametrize('mode,eval_envs,interval,async_device',[
    ('single_gpu',2,1,None),('train_plus_async_eval',0,0,None),
    ('dual_seed',0,0,None),('single_gpu',0,0,'cuda:1')])
def test_runner_refuses_unsupported_contact_mode_before_touching_runtime(monkeypatch,mode,eval_envs,interval,async_device):
    import baselines_clean.unified_e2e_training_v414 as training
    args=SimpleNamespace(contact_rule='v421_closed',mode=mode,eval_envs=eval_envs,eval_interval=interval)
    def forbidden():raise AssertionError('Runtime configured before rejecting contact scope')
    monkeypatch.setattr(training,'configure_strict_fp32',forbidden)
    with pytest.raises(ValueError,match='V421.*deferred'):
        training.run_training_process(args,'cpu',44,async_eval_device_str=async_device)

@pytest.mark.parametrize('mode',['single_gpu','dual_seed','train_plus_async_eval'])
def test_cli_rejects_contact_in_legacy_online_and_dual_modes(monkeypatch,capsys,mode):
    import baselines_clean.unified_e2e_cli_v414 as cli
    def forbidden(*args,**kwargs):raise AssertionError('Unsupported contact CLI reached execution')
    monkeypatch.setattr(cli,'run_training_process',forbidden)
    monkeypatch.setattr(cli,'launch_dual_seed_mode',forbidden)
    with pytest.raises(SystemExit) as exc:
        cli.main(['--contact-rule','v421_closed','--mode',mode,'--device','cpu',
                  '--num-envs','2','--replay-capacity','16','--batch-size','4',
                  '--outer-steps','1','--horizon','2','--eval-envs','2','--eval-interval','1',
                  '--eval-horizon','2'])
    assert exc.value.code==2
    assert 'deferred' in capsys.readouterr().err

def test_direct_dual_launcher_rejects_contact_even_if_caller_mislabels_mode(monkeypatch):
    import baselines_clean.unified_e2e_cli_v414 as cli
    args=SimpleNamespace(contact_rule='v421_closed',mode='single_gpu',eval_envs=0,eval_interval=0)
    with pytest.raises(ValueError,match='V421.*deferred'):
        cli.launch_dual_seed_mode(args)
