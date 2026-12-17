"""Both network variants must read the same validated per-run config bytes."""
from dataclasses import asdict
import json
from pathlib import Path


def test_external_yaml_edit_does_not_change_the_second_network_variant(monkeypatch,tmp_path):
    from scripts.experiments import v422_no_route_trials as runner
    from baselines_clean.no_route_config_v422 import NoRouteStudyConfigV422
    cfg=NoRouteStudyConfigV422(horizon=2,episodes=1)
    config=tmp_path/'input.yaml';config.write_text(json.dumps(asdict(cfg)))
    checkpoint=tmp_path/'policy.pt';checkpoint.write_bytes(b'frozen policy fixture')
    monkeypatch.setattr(runner,'bank',lambda *a:{'identity':{}})
    calls=[]
    def run(command,**kwargs):
        variant=command[command.index('--variant')+1]
        child_cfg=NoRouteStudyConfigV422.from_yaml(command[command.index('--config')+1])
        folder=Path(command[command.index('--output')+1]);folder.mkdir()
        row=dict(status='COMPLETE',config=asdict(child_cfg),
            actor_checkpoint_sha256=runner.hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            case_identity={},oracle=dict(eval_overflow=0))
        (folder/'RESULT.json').write_text(json.dumps(row))
        calls.append(command)
        if len(calls)==1:config.write_text(json.dumps({**asdict(cfg),'horizon':3}))
        return type('Result',(),dict(returncode=0))()
    monkeypatch.setattr(runner.subprocess,'run',run)
    output=tmp_path/'study'
    assert runner.main(['--checkpoint',str(checkpoint),'--config',str(config),
                        '--output',str(output),'--device','cpu'])==0
    data=json.loads((output/'RESULTS.json').read_text())
    assert [r['config']['horizon'] for r in data['results']]==[2,2]
    assert all(Path(c[c.index('--config')+1])!=config for c in calls)
