from pathlib import Path
import pytest
from baselines_clean import unified_e2e_cli_v414 as runner


def gpu_launcher(monkeypatch):
    seen=[]
    monkeypatch.setattr(runner.torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(runner.torch.cuda,'device_count',lambda:2)
    class Child:
        def wait(self):return 0
    def spawn(command,env):seen.append(command);return Child()
    monkeypatch.setattr(runner.subprocess,'Popen',spawn)
    return seen


def test_dual_seed_namespaces_files_and_preserves_replay_capacity(monkeypatch,tmp_path):
    seen=gpu_launcher(monkeypatch)
    cfg=runner.build_parser().parse_args(['--checkpoint-dir',str(tmp_path),'--replay-capacity','4096'])
    runner.launch_dual_seed_mode(cfg)
    assert len(seen)==2
    for command,seed in zip(seen,[44,45]):
        assert Path(command[command.index('--checkpoint-dir')+1])==tmp_path/f'seed{seed}'
        assert command[command.index('--replay-capacity')+1]=='4096'


@pytest.mark.parametrize('flag,value',[('resume_from',Path('old.pt')),('wandb_online',True),
    ('training_fig10_metrics',True),('actor_snapshot_every',150),('training_top20',True),
    ('compress_logs',True),('hf_log_repo','owner/private-logs'),
    ('hf_upload_interval_s',180.),('log_archive_bytes',1024*1024)])
def test_direct_launcher_refuses_unsupported_single_run_options(monkeypatch,flag,value):
    seen=gpu_launcher(monkeypatch);cfg=runner.build_parser().parse_args([]);setattr(cfg,flag,value)
    with pytest.raises(ValueError):runner.launch_dual_seed_mode(cfg)
    assert not seen
