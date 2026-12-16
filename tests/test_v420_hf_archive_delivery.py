from types import SimpleNamespace
import json
from baselines_clean.journal_v420 import append_records,read_jsonl_lines
from baselines_clean.log_archiver_v420 import LogArchiverV420


class API:
    def __init__(self):self.commits=[];self.fail=True
    def create_repo(self,**kwargs):assert kwargs['private'] and kwargs['repo_type']=='dataset'
    def repo_info(self,**kwargs):return SimpleNamespace(private=True)
    def create_commit(self,**kwargs):
        if self.fail:raise ConnectionError('offline')
        self.commits.append(kwargs);return SimpleNamespace(oid='abc123')


def test_failed_batch_preserves_offsets_and_retry_uploads_all_shards_once(tmp_path):
    api=API();now=[1000.]
    for name in ('training_diagnostics.jsonl','fig10_training_windows.jsonl'):
        append_records(tmp_path/name,[{'step':i,'reward':1.25} for i in range(100)])
    archiver=LogArchiverV420(tmp_path,repo_id='owner/private-logs',api=api,
                           minimum_bytes=1,clock=lambda:now[0])
    # Close worker first: it compacts and its initial network failure is durable.
    state=archiver.close()
    assert state['status']=='RETRY_PENDING' and not state['files']
    assert len(read_jsonl_lines(tmp_path/'training_diagnostics.jsonl'))==100
    api.fail=False;now[0]+=10
    archiver.process(force=True)
    assert len(api.commits)==1
    assert len(api.commits[0]['operations'])==6  # 2x (Zstd + Parquet + index)
    assert archiver.state['remote_delivery_confirmed']
    archiver.process(force=True)
    assert len(api.commits)==1
    # A resumed session owns a new namespace; its offsets cannot skip old bytes.
    resumed=LogArchiverV420(tmp_path,repo_id='owner/private-logs',api=api,minimum_bytes=1)
    resumed.close()
    assert resumed.prefix!=archiver.prefix
