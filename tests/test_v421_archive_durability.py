"""Small journals, forced retry and process restart retain remote log custody."""
from baselines_clean.journal_v420 import append_records
from baselines_clean.log_archiver_v420 import LogArchiverV420
from tests.test_v420_hf_archive_delivery import API


def test_small_journal_is_uploaded_after_time_limit_without_clean_shutdown(tmp_path):
    api=API();api.fail=False;now=[1.]
    a=LogArchiverV420(tmp_path,repo_id='owner/private-logs',api=api,
                      upload_interval_s=180,clock=lambda:now[0])
    a.close()
    append_records(tmp_path/'training_diagnostics.jsonl',[{'step':1,'point':{'x':2.}}])
    now[0]+=181
    a.process()
    assert len(api.commits)==1,'a tiny journal must not wait for 8 MiB or clean exit'


def test_explicit_final_flush_retries_even_inside_backoff(tmp_path):
    api=API();now=[1000.]
    append_records(tmp_path/'training_diagnostics.jsonl',[{'step':1}])
    a=LogArchiverV420(tmp_path,repo_id='owner/private-logs',api=api,clock=lambda:now[0])
    assert a.close()['status']=='RETRY_PENDING'
    api.fail=False
    a.process(force=True)
    assert len(api.commits)==1


def test_same_run_restart_reuses_namespace_and_uploaded_offsets(tmp_path):
    api=API();api.fail=False
    append_records(tmp_path/'training_diagnostics.jsonl',[{'step':1}])
    a=LogArchiverV420(tmp_path,repo_id='owner/private-logs',api=api)
    a.close();count=len(api.commits)
    b=LogArchiverV420(tmp_path,repo_id='owner/private-logs',api=api)
    b.close()
    assert b.prefix==a.prefix
    assert len(api.commits)==count
    files=[op.path_in_repo for call in api.commits for op in call['operations']]
    assert not any(name.endswith('.parquet') for name in files),'upload one canonical lossless copy'
