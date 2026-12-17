"""SDK log acceptance cannot be reported as a successful remote finish."""
import json
import pytest
from tests.test_v419_wandb_three_sections import _Wandb


def local_points(*args,**kwargs):
    return dict(training=[{'Training/vector_step':8,'Training/q1_mean':3.}],
                evaluation=[],test=None,best=None)


def test_finish_failure_remains_pending_after_all_scalars_were_accepted(tmp_path,monkeypatch):
    from scripts import v419_wandb_three_sections as publisher
    fake=_Wandb();initialize=fake.init
    def init(**kwargs):
        run=initialize(**kwargs)
        def fail():raise ConnectionError('injected finish failure')
        run.finish=fail
        return run
    fake.init=init
    monkeypatch.setattr(publisher,'local_phase_data',local_points)
    with pytest.warns(RuntimeWarning,match='finish failed'):
        result=publisher.sync(run_dir=tmp_path,project='unit-test',algo='matd3',wandb_module=fake)
    assert result['status']=='DELIVERY_PENDING'
    assert not result['remote_delivery_confirmed']
    assert json.loads((tmp_path/'wandb_three_sections_run.json').read_text())['delivery_pending']
    assert (tmp_path/'wandb_pending_scalars.jsonl').is_file()


def test_offline_finish_reports_only_local_retention(tmp_path,monkeypatch):
    from scripts import v419_wandb_three_sections as publisher
    monkeypatch.setattr(publisher,'local_phase_data',local_points)
    result=publisher.sync(run_dir=tmp_path,project='unit-test',algo='matd3',
                          wandb_module=_Wandb(),mode='offline')
    assert result['status']=='OFFLINE_LOCAL_RETAINED'
    assert not result['remote_delivery_confirmed']


def test_completed_online_sdk_finish_is_the_success_boundary(tmp_path,monkeypatch):
    from scripts import v419_wandb_three_sections as publisher
    monkeypatch.setattr(publisher,'local_phase_data',local_points)
    result=publisher.sync(run_dir=tmp_path,project='unit-test',algo='matd3',wandb_module=_Wandb())
    assert result['status']=='SYNC_DONE'
    assert result['remote_delivery_confirmed']
