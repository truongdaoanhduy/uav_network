"""A paired study must consume one frozen configuration and reject invalid Val."""
from dataclasses import asdict
import json
from pathlib import Path
import pytest


def test_external_yaml_change_between_real_children_cannot_change_budget(monkeypatch,tmp_path):
    from scripts.experiments import v421_pre_tanh_reduction_trials as runner
    from baselines_clean.pre_tanh_study_config_v421 import PreTanhStudyConfigV421
    cfg=PreTanhStudyConfigV421(num_envs=2,batch_size=4,replay_capacity=32,
        outer_steps=8,horizon=4,eval_episodes=2,log_interval=4)
    config=tmp_path/'tiny.yaml';config.write_text(json.dumps(asdict(cfg)))
    original=runner.subprocess.run
    calls=[]
    def run(command,**kwargs):
        result=original(command,**kwargs)
        if '--variant' in command:
            calls.append(command)
            if len(calls)==1:
                config.write_text(json.dumps({**asdict(cfg),'outer_steps':9}))
        return result
    monkeypatch.setattr(runner.subprocess,'run',run)
    output=tmp_path/'study'
    assert runner.main(['--config',str(config),'--output',str(output),'--device','cpu'])==0
    data=json.loads((output/'RESULTS.json').read_text())
    assert [r['outer_steps'] for r in data['results']]==[8,8]
    assert data['results'][0]['updates']==data['results'][1]['updates']
    assert all(Path(c[c.index('--config')+1])!=config for c in calls)


def test_v421_parent_rejects_an_overflow_result_even_if_child_reports_complete(monkeypatch,tmp_path):
    from scripts.experiments import v421_pre_tanh_reduction_trials as runner
    from baselines_clean.pre_tanh_study_config_v421 import PreTanhStudyConfigV421
    cfg=PreTanhStudyConfigV421()
    config=tmp_path/'config.json';config.write_text(json.dumps(asdict(cfg)))
    monkeypatch.setattr(runner,'prepare_bank',lambda *a:{})
    def run(command,**kwargs):
        variant=command[command.index('--variant')+1]
        row=dict(status='COMPLETE',study_config=asdict(cfg),outer_steps=cfg.outer_steps,
            env_steps=cfg.outer_steps*cfg.num_envs,updates=3972,
            pre_tanh_reduction=variant,validation=dict(eval_overflow=1))
        folder=Path(command[command.index('--output')+1])/variant
        folder.mkdir();(folder/'RESULT.json').write_text(json.dumps(row))
        return type('Result',(),dict(returncode=0))()
    monkeypatch.setattr(runner.subprocess,'run',run)
    with pytest.raises(RuntimeError,match='overflow'):
        runner.main(['--config',str(config),'--output',str(tmp_path/'study'),'--device','cpu'])
    assert not (tmp_path/'study/STATUS.json').exists() or json.loads(
        (tmp_path/'study/STATUS.json').read_text()).get('status')!='COMPLETE'
