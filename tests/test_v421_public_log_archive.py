"""Public log storage is explicit, and must not silently change a resumed run."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from baselines_clean.journal_v420 import append_records
from baselines_clean.log_archiver_v420 import LogArchiverV420


class PublicAPI:
    def __init__(self):self.commits=[];self.create_calls=[]
    def create_repo(self,**kwargs):self.create_calls.append(kwargs)
    def repo_info(self,**kwargs):return SimpleNamespace(private=False)
    def create_commit(self,**kwargs):
        self.commits.append(kwargs)
        return SimpleNamespace(oid='public-fixture-commit')


def test_explicit_public_archive_and_same_visibility_restart(tmp_path):
    api=PublicAPI()
    append_records(tmp_path/'training_diagnostics.jsonl',[{'synthetic_fixture':True,'step':1}])
    archive=LogArchiverV420(tmp_path,repo_id='owner/public-logs',api=api,repo_visibility='public')
    assert archive.close()['status']=='SYNCED'
    assert api.create_calls[0]['private'] is False
    assert len(api.commits)==1
    resumed=LogArchiverV420(tmp_path,repo_id='owner/public-logs',api=api,repo_visibility='public')
    resumed.close()
    assert resumed.prefix==archive.prefix and len(api.commits)==1


def test_default_private_contract_cannot_publish_into_public_repo(tmp_path):
    api=PublicAPI()
    append_records(tmp_path/'training_diagnostics.jsonl',[{'step':1}])
    archive=LogArchiverV420(tmp_path,repo_id='owner/public-logs',api=api)
    assert archive.close()['status']=='RETRY_PENDING'
    assert not api.commits


def test_resume_cannot_silently_change_visibility(tmp_path):
    archive=LogArchiverV420(tmp_path,repo_id='owner/public-logs',api=PublicAPI(),repo_visibility='public')
    archive.close()
    with pytest.raises(ValueError,match='contract|visibility'):
        LogArchiverV420(tmp_path,repo_id='owner/public-logs',api=PublicAPI(),repo_visibility='private')


def test_train_preset_forwards_public_choice_to_runner():
    root=Path(__file__).resolve().parents[1]
    run=subprocess.run([sys.executable,str(root/'scripts/v421_train_only_utd4.py'),
        '--algo','matd3','--outer-steps','8','--dry-run','--hf-log-repo','owner/public-logs',
        '--hf-log-visibility','public'],capture_output=True,text=True,cwd=root)
    assert run.returncode==0,run.stderr
    payload=json.loads(run.stdout);command=payload['command']
    assert command[command.index('--hf-log-visibility')+1]=='public'
    assert payload['hf_log_visibility']=='public'


def test_public_preset_requires_an_explicit_repository():
    from scripts.v419_train_only_utd4 import build_parser,make_command
    args=build_parser().parse_args(['--algo','matd3','--outer-steps','8',
                                  '--hf-log-visibility','public'])
    with pytest.raises(ValueError,match='requires --hf-log-repo'):make_command(args)


def test_public_request_rejects_an_existing_private_repository(tmp_path):
    class PrivateAPI(PublicAPI):
        def repo_info(self,**kwargs):return SimpleNamespace(private=True)
    api=PrivateAPI()
    append_records(tmp_path/'training_diagnostics.jsonl',[{'step':1}])
    archive=LogArchiverV420(tmp_path,repo_id='owner/existing-private',api=api,repo_visibility='public')
    assert archive.close()['status']=='RETRY_PENDING'
    assert not api.commits


def test_deferred_public_request_requires_explicit_repository():
    from scripts.v419_deferred_val100_test1000 import execute
    with pytest.raises(ValueError,match='requires --hf-log-repo'):
        execute(SimpleNamespace(hf_log_visibility='public',hf_log_repo=None))


def test_training_hook_carries_explicit_visibility(tmp_path,monkeypatch):
    import torch
    from baselines_clean import log_archiver_v420
    from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook
    received={}
    class Archive:
        def __init__(self,root,**kwargs):received.update(kwargs)
        def close(self):pass
    monkeypatch.setattr(log_archiver_v420,'LogArchiverV420',Archive)
    args=SimpleNamespace(checkpoint_dir=tmp_path,compress_logs=True,wandb_online=False,
                         hf_log_repo='owner/public-logs',hf_log_visibility='public')
    hook=V419WandbTrainingHook(args,seed=44,start_step=0,device=torch.device('cpu'))
    hook.attach(SimpleNamespace(),None,None);hook.close()
    assert received['repo_visibility']=='public'
