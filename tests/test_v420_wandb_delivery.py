import json
import pytest
from baselines_clean.v419_wandb_three_sections import ThreeSectionWandb
from tests.test_v419_wandb_three_sections import _Wandb


def reporter(root,module,**kw):
    return ThreeSectionWandb(root,project='uav-test',entity=None,algo='matd3',seed=44,
                             wandb_module=module,**kw)


def test_failed_log_retains_point_and_retries_without_advancing_offset(tmp_path):
    fake=_Wandb();r=reporter(tmp_path,fake)
    def fail(point):raise OSError('network unavailable')
    r.run.log=fail
    with pytest.warns(RuntimeWarning,match='local metrics retained'):
        assert not r.emit_training({'Training/vector_step':5,'Training/q1_mean':3.})
    assert r.data['last_training_step']==-1
    assert json.loads((tmp_path/'wandb_pending_scalars.jsonl').read_text())['Training/q1_mean']==3.
    again=_Wandb();new=reporter(tmp_path,again)
    assert new.data['last_training_step']==5
    assert again.runs[0].rows==[{'Training/vector_step':5,'Training/q1_mean':3.,'env_step':5*1024}]


def test_init_and_finish_failure_do_not_abort_and_rollback_prunes_future(tmp_path):
    fake=_Wandb()
    def fail(**kw):raise TimeoutError('offline')
    fake.init=fail
    with pytest.warns(RuntimeWarning):r=reporter(tmp_path,fake)
    assert not r.emit_training({'Training/vector_step':10,'Training/q1_mean':1.})
    r.close()
    live=_Wandb();again=reporter(tmp_path,live,training_resume_step=5)
    assert not live.runs[0].rows
    def fail_finish():raise ConnectionError('offline')
    again.run.finish=fail_finish
    with pytest.warns(RuntimeWarning):again.close()


@pytest.mark.parametrize('failure', ['finish', 'crash'])
def test_uncertain_sdk_delivery_replays_accepted_points_in_a_new_run(tmp_path, failure):
    fake=_Wandb();r=reporter(tmp_path,fake)
    point={'Training/vector_step':5,'Training/q1_mean':3.}
    assert r.emit_training(point)
    previous=r.data['run_id']
    if failure=='finish':
        def fail_finish():raise ConnectionError('offline')
        r.run.finish=fail_finish
        with pytest.warns(RuntimeWarning):r.close()
    again=_Wandb();new=reporter(tmp_path,again)
    assert again.runs[0].rows==[{**point,'env_step':5*1024}]
    assert new.data['run_id']!=previous
    assert new.data['previous_runs'][-1]['run_id']==previous
    new.close()
