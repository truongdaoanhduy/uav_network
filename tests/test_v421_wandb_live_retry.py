"""Transient SDK failures must retry retained points before advancing offsets."""
import json
import pytest
from tests.test_v420_wandb_delivery import reporter
from tests.test_v419_wandb_three_sections import _Wandb


def training(step):
    return {'Training/vector_step':step,'Training/q1_mean':float(step)}


def flaky_log(run,failures):
    actual=run.log
    attempts=[]
    def log(point):
        attempts.append(dict(point))
        if len(attempts)<=failures:raise ConnectionError('temporary transport failure')
        actual(point)
    run.log=log
    return attempts


def test_live_retry_keeps_handle_and_sends_backlog_before_new_points(tmp_path):
    r=reporter(tmp_path,_Wandb());run=r.run
    attempts=flaky_log(run,2)
    with pytest.warns(RuntimeWarning):assert not r.emit_training(training(5))
    assert r.run is run
    with pytest.warns(RuntimeWarning):assert not r.emit_training(training(6))
    assert r.data['last_training_step']==-1
    assert r.emit_training(training(7))
    assert [p['Training/vector_step'] for p in run.rows]==[5,6,7]
    assert r.data['last_training_step']==7
    assert len((tmp_path/'wandb_pending_scalars.jsonl').read_text().splitlines())==3


def test_cross_phase_retry_does_not_skip_failed_training_point(tmp_path):
    r=reporter(tmp_path,_Wandb());run=r.run;flaky_log(run,1)
    with pytest.warns(RuntimeWarning):assert not r.emit_training(training(5))
    assert r.emit_evaluation([{'Evaluation/vector_step':10,'Evaluation/return_mean':2.}])==1
    assert 'Training/vector_step' in run.rows[0]
    assert 'Evaluation/vector_step' in run.rows[1]
    assert r.data['last_training_step']==5


def test_close_retries_last_failed_point_before_confirming_finish(tmp_path):
    r=reporter(tmp_path,_Wandb());run=r.run;flaky_log(run,1)
    with pytest.warns(RuntimeWarning):assert not r.emit_training(training(5))
    r.close()
    assert [p['Training/vector_step'] for p in run.rows]==[5]
    assert r.data['delivery_pending'] is False


def test_failed_backlog_does_not_become_synced_when_finish_returns(tmp_path):
    r=reporter(tmp_path,_Wandb());flaky_log(r.run,100)
    with pytest.warns(RuntimeWarning):assert not r.emit_training(training(5))
    with pytest.warns(RuntimeWarning):r.close()
    assert r.data['delivery_pending'] is True


def test_summary_failure_keeps_test_unpublished_and_retriable(tmp_path):
    r=reporter(tmp_path,_Wandb());run=r.run
    class Summary(dict):
        count=0
        def update(self,values):
            self.count+=1
            if self.count==1:raise ConnectionError('summary unavailable')
            super().update(values)
    run.summary=Summary()
    point={'Test/best_actor_step':8,'Test/return_mean':3.}
    with pytest.warns(RuntimeWarning):assert not r.emit_test(point)
    assert not r.data['test_published']
    r.close()
    assert r.data['test_published']
    assert run.summary['Test/return_mean']==3.


def test_init_failure_repeated_local_points_do_not_duplicate_spool(tmp_path):
    fake=_Wandb()
    def fail(**kwargs):raise ConnectionError('init unavailable')
    fake.init=fail
    with pytest.warns(RuntimeWarning):r=reporter(tmp_path,fake)
    assert not r.emit_training(training(5))
    assert not r.emit_training(training(5))
    rows=(tmp_path/'wandb_pending_scalars.jsonl').read_text().splitlines()
    assert len(rows)==1


def test_scalar_test_failure_survives_restart_with_local_journal(tmp_path):
    r=reporter(tmp_path,_Wandb());flaky_log(r.run,100)
    point={'Test/best_actor_step':8,'Test/return_mean':3.}
    with pytest.warns(RuntimeWarning):assert not r.emit_test(point)
    with pytest.warns(RuntimeWarning):r.close()
    live=_Wandb();again=reporter(tmp_path,live)
    assert again.data['test_published']
    assert live.runs[0].rows==[{**point,'env_step':8*1024}]


def test_rich_test_payload_keeps_sdk_object_until_live_retry(tmp_path):
    r=reporter(tmp_path,_Wandb());run=r.run;flaky_log(run,1)
    histogram=object()
    point={'Test/best_actor_step':8,'Test/return_mean':3.,'Test/distribution':histogram}
    with pytest.warns(RuntimeWarning):assert not r.emit_test(point)
    r.close()
    assert r.data['test_published']
    assert run.rows[-1]['Test/distribution'] is histogram


def test_rollback_does_not_republish_future_test_point(tmp_path):
    r=reporter(tmp_path,_Wandb());flaky_log(r.run,100)
    with pytest.warns(RuntimeWarning):
        assert not r.emit_test({'Test/best_actor_step':8,'Test/return_mean':3.})
    with pytest.warns(RuntimeWarning):r.close()
    live=_Wandb();again=reporter(tmp_path,live,training_resume_step=5)
    assert not live.runs[0].rows
    assert not again.data['test_published']


def test_accept_then_raise_is_explicitly_at_least_once_not_exactly_once(tmp_path):
    r=reporter(tmp_path,_Wandb());run=r.run;actual=run.log
    calls=0
    def ambiguous(point):
        nonlocal calls
        calls+=1;actual(point)
        if calls==1:raise ConnectionError('acceptance acknowledgement lost')
    run.log=ambiguous
    with pytest.warns(RuntimeWarning):assert not r.emit_training(training(5))
    assert r.emit_training(training(6))
    assert [p['Training/vector_step'] for p in run.rows]==[5,5,6]


@pytest.mark.parametrize('phase',['training','evaluation'])
def test_optional_null_metric_does_not_drop_the_whole_durable_point(tmp_path,phase):
    r=reporter(tmp_path,_Wandb());run=r.run;flaky_log(run,1)
    if phase=='training':
        point={'Training/vector_step':5,'Training/q1_mean':None}
        send=lambda:r.emit_training(point)
    else:
        point={'Evaluation/vector_step':5,'Evaluation/matured_pdr_pct':None}
        send=lambda:r.emit_evaluation([point])
    with pytest.warns(RuntimeWarning):assert not send()
    r.close()
    assert run.rows==[{**point,'env_step':5*1024}]
    assert json.loads((tmp_path/'wandb_pending_scalars.jsonl').read_text())==point
